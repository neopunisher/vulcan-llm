//! A subset of the Ollama HTTP API (/api/generate, /api/chat, /api/tags,
//! /api/show, /api/ps, /api/version) and of the OpenAI one as llama-server
//! serves it (/v1/chat/completions, /v1/models, /health).
//!
//! Every GGUF in the models folder is listed and can be asked for by name; one
//! is resident at a time (4 GB of VRAM), so asking for another unloads the
//! current one and loads it, like Ollama. Requests are served first come,
//! first served. Generations on the resident model run side by side, up to the
//! model's sequence slots, decoded as one batch (`Engine::serve_batch`, on its
//! own thread); a decision request or a model swap waits for them to finish
//! and runs alone.
//!
//! `GET /.well-known/llm-upstream-status` reports the queue, the resident
//! model and the model loads the queue will cause, in the
//! `llm-upstream-status/1` format (opensourcellmrouter's
//! `docs/upstream-status.md`), so a router can show them.

use crate::engine::{Engine, Job as GenJob, Request, Stats};
use crate::sampler::Params;
use crate::tokenizer::Message;
use anyhow::{anyhow, Result};
use serde::Deserialize;
use serde_json::{json, Value};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::collections::{HashMap, VecDeque};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tiny_http::{Header, Method, Response, Server};

const MAX_BODY: u64 = 4 << 20;

#[derive(Deserialize, Default)]
#[serde(default)]
struct Options {
    temperature: Option<f32>,
    top_k: Option<usize>,
    top_p: Option<f32>,
    min_p: Option<f32>,
    repeat_penalty: Option<f32>,
    repeat_last_n: Option<usize>,
    seed: Option<u64>,
    num_predict: Option<i64>,
    stop: Vec<String>,
}

#[derive(Deserialize)]
struct ChatMessage {
    role: String,
    #[serde(default)]
    content: String,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct Body {
    model: Option<String>,
    prompt: String,
    system: Option<String>,
    raw: bool,
    messages: Vec<ChatMessage>,
    stream: Option<bool>,
    options: Options,
}

struct Info {
    name: String,
    size: u64,
    vram: u64,
    details: Value,
}

/// RFC 3339 UTC timestamp.
fn now() -> String {
    let d = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
    let secs = d.as_secs() as i64;
    // civil-from-days (Howard Hinnant)
    let z = secs.div_euclid(86400) + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + (month <= 2) as i64;
    let t = secs.rem_euclid(86400);
    format!("{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}.{:09}Z", t / 3600, t / 60 % 60, t % 60, d.subsec_nanos())
}

fn header(k: &str, v: &str) -> Header {
    Header::from_bytes(k.as_bytes(), v.as_bytes()).expect("static header")
}

fn reply(req: tiny_http::Request, status: u16, body: Value) {
    let r = Response::from_string(body.to_string())
        .with_status_code(status)
        .with_header(header("Content-Type", "application/json"));
    let _ = req.respond(r);
}

/// Browsers send Origin on cross-site requests; only local pages may drive the GPU.
fn origin_allowed(origin: &str) -> bool {
    let rest = origin.split_once("://").map_or("", |x| x.1);
    ["localhost", "127.0.0.1", "[::1]"]
        .iter()
        .any(|h| rest.strip_prefix(h).is_some_and(|t| t.is_empty() || t.starts_with(':')))
}

/// Loads a GGUF into a ready engine (supplied by main: context size, VRAM options).
pub type Loader = dyn Fn(&Path) -> Result<Engine> + Send + Sync;

/// The models a client can ask for: every `.gguf` in `dir` by its lower-case
/// file stem, plus `alias` for the default model.
struct Catalog {
    dir: PathBuf,
    default: PathBuf,
    alias: Option<String>,
}

fn stem(p: &Path) -> String {
    p.file_stem().map(|s| s.to_string_lossy().to_lowercase()).unwrap_or_default()
}

impl Catalog {
    /// (name, path, file size), the default model's alias first. Read on each
    /// call, so files added to the folder show up without a restart.
    fn list(&self) -> Vec<(String, PathBuf, u64)> {
        let size = |p: &Path| std::fs::metadata(p).map_or(0, |m| m.len());
        let mut files: Vec<PathBuf> = std::fs::read_dir(&self.dir)
            .map(|d| d.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().is_some_and(|e| e == "gguf")).collect())
            .unwrap_or_default();
        if !files.contains(&self.default) {
            files.push(self.default.clone());
        }
        files.sort();
        let mut out: Vec<_> = self.alias.iter().map(|a| (a.clone(), self.default.clone(), size(&self.default))).collect();
        out.extend(files.into_iter().map(|p| (stem(&p), size(&p), p)).map(|(n, sz, p)| (n, p, sz)));
        out
    }

    /// A requested name: the alias, a file stem (any case, Ollama's ":latest"
    /// suffix ignored), or nothing for whatever is loaded.
    fn resolve(&self, name: &str) -> Option<PathBuf> {
        let want = name.strip_suffix(":latest").unwrap_or(name).to_lowercase();
        self.list().into_iter().find(|(n, ..)| n.to_lowercase() == want).map(|(_, p, _)| p)
    }

    fn name_of(&self, p: &Path) -> String {
        match &self.alias {
            Some(a) if p == self.default => a.clone(),
            _ => stem(p),
        }
    }
}

struct State {
    engine: Option<Engine>,
    path: PathBuf,
    info: Option<Info>,
}

/// One request that needs the engine.
struct Job {
    id: String,
    kind: &'static str,
    endpoint: String,
    /// None = whatever model is resident when it runs
    want: Option<PathBuf>,
    state: &'static str,
    queued_ms: u64,
    started_ms: Option<u64>,
    /// a generation, which may run beside others on the same model
    batch: bool,
}

struct Resident {
    path: PathBuf,
    name: String,
    size: u64,
    vram: u64,
    loaded_ms: u64,
    /// generations it can run at once
    slots: usize,
}

#[derive(Default)]
struct QueueState {
    seq: u64,
    waiting: VecDeque<Job>,
    running: Vec<Job>,
    resident: Option<Resident>,
    /// (model name, since)
    loading: Option<(String, u64)>,
    /// last load time per model name, ms
    load_ms: HashMap<String, u64>,
}

/// First come, first served access to the engine. It has its own lock, so
/// the status endpoint never waits on a running generation.
#[derive(Default)]
struct Queue {
    q: Mutex<QueueState>,
    cv: Condvar,
}

impl Queue {
    fn lock(&self) -> MutexGuard<'_, QueueState> {
        self.q.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Wait until every job queued before this one has started, and the
    /// running ones allow it: a generation joins other generations on the
    /// resident model while it has free slots; anything else runs alone.
    fn enter(&self, kind: &'static str, endpoint: &str, want: Option<PathBuf>, batch: bool) -> Turn<'_> {
        let mut q = self.lock();
        q.seq += 1;
        let id = format!("q{}", q.seq);
        q.waiting.push_back(Job { id: id.clone(), kind, endpoint: endpoint.into(), want, state: "waiting", queued_ms: unix_ms(), started_ms: None, batch });
        let may_start = |q: &QueueState| {
            let Some(j) = q.waiting.front().filter(|j| j.id == id) else { return false };
            q.running.is_empty()
                || (j.batch
                    && q.loading.is_none()
                    && q.resident.as_ref().is_some_and(|r| {
                        // every running job is a generation on the resident model (one
                        // that is about to swap it runs alone)
                        let on = |w: &Option<PathBuf>| w.as_ref().is_none_or(|w| *w == r.path);
                        q.running.len() < r.slots && on(&j.want) && q.running.iter().all(|x| x.batch && on(&x.want))
                    }))
        };
        while !may_start(&q) {
            q = self.cv.wait(q).unwrap_or_else(|p| p.into_inner());
        }
        let mut job = q.waiting.pop_front().expect("own job");
        job.state = "running";
        job.started_ms = Some(unix_ms());
        q.running.push(job);
        drop(q);
        // the next in line may be able to join
        self.cv.notify_all();
        Turn { queue: self, id }
    }
}

/// A running job's hold on the engine; dropping it (even in a panic) lets
/// the next job in.
struct Turn<'a> {
    queue: &'a Queue,
    id: String,
}

impl Turn<'_> {
    fn set_state(&self, q: &mut QueueState, state: &'static str) {
        if let Some(j) = q.running.iter_mut().find(|j| j.id == self.id) {
            j.state = state;
        }
    }
}

impl Drop for Turn<'_> {
    fn drop(&mut self) {
        let mut q = self.queue.lock();
        if let Some(i) = q.running.iter().position(|j| j.id == self.id)
            && q.running.remove(i).state == "loading"
        {
            q.loading = None;
        }
        drop(q);
        self.queue.cv.notify_all();
    }
}

/// What a generation hands back to its request's thread.
enum Ev {
    /// the request was accepted and its prompt is being evaluated
    Started,
    Text(String),
    Done(Stats),
    Failed(String),
    /// the request cannot be served (HTTP 400)
    Rejected(String),
}

type Build = Box<dyn FnOnce(&Engine) -> std::result::Result<Request, String> + Send>;

/// A generation for the batch thread: `build` makes the engine request (it
/// needs the tokenizer); events go back through `tx`.
struct Pending {
    build: Build,
    tx: Sender<Ev>,
}

struct Shared {
    queue: Queue,
    state: Mutex<State>,
    /// generations admitted by the queue, for the batch thread
    inbox: Mutex<Vec<Pending>>,
    inbox_cv: Condvar,
    decisions: Mutex<crate::decide::Store>,
    catalog: Catalog,
    load: Box<Loader>,
}

fn info_of(engine: &Engine, name: String) -> Info {
    let m = &engine.model;
    let arch = m.gguf.s("general.architecture").unwrap_or("");
    Info {
        name,
        size: m.vram_bytes + m.host_bytes + m.cpu_bytes,
        vram: m.vram_bytes,
        details: json!({"format": "gguf", "family": arch, "families": [arch],
            "parameter_size": m.gguf.s("general.size_label").unwrap_or(""),
            "quantization_level": if m.gguf.u("general.file_type").ok() == Some(15) { "Q4_K_M" } else { "" }}),
    }
}

/// Forget every sequence slot's cache (after a panic left it in doubt).
fn reset_cache(e: &mut Engine) {
    for s in 0..e.model.n_slots {
        e.model.truncate_slot(s, 0);
    }
}

impl Shared {
    fn resolve(&self, model: Option<&str>) -> std::result::Result<Option<PathBuf>, (u16, String)> {
        Ok(match model.filter(|m| !m.is_empty()) {
            None => None,
            Some(m) => Some(self.catalog.resolve(m).ok_or_else(|| {
                let names: Vec<_> = self.catalog.list().into_iter().map(|(n, ..)| n).collect();
                (404, format!("model '{m}' not found; available: {}", names.join(", ")))
            })?),
        })
    }

    /// The engine, its state reset if a panic poisoned the lock.
    fn lock_state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|p| {
            let mut g = p.into_inner();
            if let Some(e) = g.engine.as_mut() {
                reset_cache(e);
            }
            g
        })
    }

    /// Wait for this request's turn, then lock the engine with `model`
    /// (None/empty = whatever is loaded) resident, swapping models if needed.
    /// Hold the Turn as long as the engine. Err is (HTTP status, message).
    fn engine(&self, model: Option<&str>, kind: &'static str, endpoint: &str) -> std::result::Result<(Turn<'_>, MutexGuard<'_, State>), (u16, String)> {
        let requested = self.resolve(model)?;
        let turn = self.queue.enter(kind, endpoint, requested.clone(), false);
        let st = self.load(&turn, requested)?;
        Ok((turn, st))
    }

    /// Queue a generation on `model`: once the queue lets it in (loading the
    /// model first if it runs alone), the batch thread runs it. Returns the
    /// turn to hold until it ends, its events and the model's name.
    fn generation(
        &self,
        model: Option<&str>,
        kind: &'static str,
        endpoint: &str,
        build: Build,
    ) -> std::result::Result<(Turn<'_>, Receiver<Ev>, String), (u16, String)> {
        let requested = self.resolve(model)?;
        let turn = self.queue.enter(kind, endpoint, requested.clone(), true);
        // joining others means the model is resident; alone, it may need loading
        let resident = |q: &QueueState| q.resident.as_ref().filter(|r| requested.as_ref().is_none_or(|w| *w == r.path)).map(|r| r.name.clone());
        let known = resident(&self.queue.lock());
        let name = match known {
            Some(n) => n,
            None => {
                drop(self.load(&turn, requested.clone())?);
                resident(&self.queue.lock()).ok_or((500, "model not loaded".to_string()))?
            }
        };
        let (tx, rx) = channel();
        self.inbox.lock().unwrap_or_else(|p| p.into_inner()).push(Pending { build, tx });
        self.inbox_cv.notify_all();
        Ok((turn, rx, name))
    }

    /// Lock the engine with `requested` (None = whatever is loaded) resident.
    fn load(&self, turn: &Turn, requested: Option<PathBuf>) -> std::result::Result<MutexGuard<'_, State>, (u16, String)> {
        let mut st = self.lock_state();
        let want = requested.unwrap_or_else(|| st.path.clone());
        if st.engine.is_none() || st.path != want {
            // free the old model's VRAM before loading the next
            st.engine = None;
            st.info = None;
            let name = self.catalog.name_of(&want);
            {
                let mut q = self.queue.lock();
                q.resident = None;
                q.loading = Some((name.clone(), unix_ms()));
                turn.set_state(&mut q, "loading");
            }
            let t = Instant::now();
            eprintln!("loading {}", want.display());
            let engine = (self.load)(&want).map_err(|e| (500, format!("loading {}: {e:#}", want.display())))?;
            eprintln!("loaded {} in {:.1}s", stem(&want), t.elapsed().as_secs_f32());
            let info = info_of(&engine, name.clone());
            {
                let mut q = self.queue.lock();
                q.load_ms.insert(name.clone(), t.elapsed().as_millis() as u64);
                q.loading = None;
                let slots = engine.model.n_slots;
                q.resident = Some(Resident { path: want.clone(), name, size: info.size, vram: info.vram, loaded_ms: unix_ms(), slots });
                turn.set_state(&mut q, "running");
            }
            st.info = Some(info);
            st.engine = Some(engine);
            st.path = want;
        }
        Ok(st)
    }

    /// The batch thread: runs admitted generations on the resident engine,
    /// side by side, and holds the engine only while some are running.
    fn batcher(&self) {
        loop {
            {
                let mut inbox = self.inbox.lock().unwrap_or_else(|p| p.into_inner());
                while inbox.is_empty() {
                    inbox = self.inbox_cv.wait(inbox).unwrap_or_else(|p| p.into_inner());
                }
            }
            let mut st = self.lock_state();
            let Some(engine) = st.engine.as_mut() else {
                for p in std::mem::take(&mut *self.inbox.lock().unwrap_or_else(|p| p.into_inner())) {
                    let _ = p.tx.send(Ev::Failed("no model is loaded".into()));
                }
                continue;
            };
            let mut poll = |e: &Engine, _idle: bool| -> Vec<GenJob> {
                let new = std::mem::take(&mut *self.inbox.lock().unwrap_or_else(|p| p.into_inner()));
                new.into_iter()
                    .filter_map(|p| match (p.build)(e) {
                        Ok(req) => {
                            let _ = p.tx.send(Ev::Started);
                            let (tx, done) = (p.tx.clone(), p.tx);
                            Some(GenJob {
                                req,
                                emit: Box::new(move |t| tx.send(Ev::Text(t.to_string())).is_ok()),
                                done: Box::new(move |r| {
                                    let _ = done.send(match r {
                                        Ok(s) => Ev::Done(s),
                                        Err(e) => Ev::Failed(format!("{e:#}")),
                                    });
                                }),
                            })
                        }
                        Err(m) => {
                            let _ = p.tx.send(Ev::Rejected(m));
                            None
                        }
                    })
                    .collect()
            };
            // A panic drops the jobs (their threads see the channel close);
            // the caches are reset, as for a poisoned lock.
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| engine.serve_batch(&mut poll))).is_err() {
                reset_cache(engine);
            }
        }
    }

    /// The `llm-upstream-status/1` document. Reads only the queue's lock.
    fn status(&self) -> Value {
        let available: Vec<Value> = self.catalog.list().into_iter().map(|(n, _, size)| json!({"name": n, "size_bytes": size})).collect();
        let q = self.queue.lock();
        let name = |j: &Job| match &j.want {
            Some(p) => self.catalog.name_of(p),
            None => q.resident.as_ref().map_or(String::new(), |r| r.name.clone()),
        };
        let job = |j: &Job| {
            let mut v = json!({"id": j.id, "kind": j.kind, "endpoint": j.endpoint, "model": name(j), "state": j.state, "queued_ms": j.queued_ms});
            if let Some(s) = j.started_ms {
                v["started_ms"] = json!(s);
            }
            v
        };
        // walk the queue in service order; each change of model is a load
        let mut schedule = Vec::new();
        let mut current = q.resident.as_ref().map(|r| r.path.clone());
        for (i, j) in q.running.iter().chain(&q.waiting).enumerate() {
            let Some(p) = &j.want else { continue };
            if current.as_ref() == Some(p) {
                continue;
            }
            current = Some(p.clone());
            if j.state == "loading" {
                continue; // under way: `loading` reports it
            }
            let model = self.catalog.name_of(p);
            let mut e = json!({"model": model, "for_request": j.id, "requests_before": i});
            if let Some(ms) = q.load_ms.get(&model) {
                e["load_ms"] = json!(ms);
            }
            schedule.push(e);
        }
        json!({
            "spec": "llm-upstream-status/1",
            "time_ms": unix_ms(),
            "server": {"name": "vulcan", "version": env!("CARGO_PKG_VERSION")},
            "queue": {
                "concurrency": q.resident.as_ref().map_or(1, |r| r.slots),
                "running": q.running.iter().map(job).collect::<Vec<_>>(),
                "waiting": q.waiting.iter().map(job).collect::<Vec<_>>(),
            },
            "models": {
                "resident": q.resident.iter().map(|r| json!({"name": r.name, "size_bytes": r.size, "vram_bytes": r.vram, "loaded_ms": r.loaded_ms})).collect::<Vec<_>>(),
                "loading": q.loading.as_ref().map(|(n, since)| json!({"name": n, "since_ms": since})),
                "available": available,
                "schedule": schedule,
            },
            "extensions": {},
        })
    }
}

/// Where decisions and feedback persist: `$VULCAN_DECISION_LOG`, else
/// `~/.local/share/vulcan/decisions.ndjson`; "off" keeps them in memory.
fn decision_log() -> Option<PathBuf> {
    match std::env::var("VULCAN_DECISION_LOG") {
        Ok(v) if v == "off" => None,
        Ok(v) if !v.is_empty() => Some(PathBuf::from(v)),
        _ => std::env::var("HOME").ok().map(|h| PathBuf::from(h).join(".local/share/vulcan/decisions.ndjson")),
    }
}

/// Serve `default` (loaded now) and everything else in its folder on demand.
pub fn serve(default: PathBuf, alias: Option<String>, addr: &str, load: Box<Loader>) -> Result<()> {
    let dir = std::env::var("VULCAN_MODELS")
        .map(PathBuf::from)
        .unwrap_or_else(|_| default.parent().map(Path::to_path_buf).unwrap_or_default());
    let shared = Arc::new(Shared {
        queue: Queue::default(),
        state: Mutex::new(State { engine: None, path: default.clone(), info: None }),
        inbox: Mutex::new(Vec::new()),
        inbox_cv: Condvar::new(),
        decisions: Mutex::new(crate::decide::Store::open(decision_log().as_deref())?),
        catalog: Catalog { dir, default, alias },
        load,
    });
    drop(shared.engine(None, "load", "startup").map_err(|(_, e)| anyhow!(e))?);
    {
        let shared = shared.clone();
        std::thread::spawn(move || shared.batcher());
    }
    let server = Server::http(addr).map_err(|e| anyhow!("listen on {addr}: {e}"))?;
    let names: Vec<_> = shared.catalog.list().into_iter().map(|(n, ..)| n).collect();
    eprintln!("vulcan on http://{addr}; models: {}", names.join(", "));
    for req in server.incoming_requests() {
        let shared = shared.clone();
        std::thread::spawn(move || handle(req, &shared));
    }
    Ok(())
}

fn handle(mut req: tiny_http::Request, shared: &Shared) {
    let foreign = req.headers().iter().any(|h| h.field.equiv("Origin") && !origin_allowed(h.value.as_str()));
    if foreign {
        return reply(req, 403, json!({"error": "origin not allowed"}));
    }
    let path = req.url().split('?').next().unwrap_or("").to_string();
    let tags = || -> Vec<Value> {
        shared
            .catalog
            .list()
            .into_iter()
            .map(|(n, _, size)| json!({"name": n, "model": n, "size": size, "modified_at": now(), "digest": "", "details": {"format": "gguf"}}))
            .collect()
    };
    match (req.method(), path.as_str()) {
        (Method::Get | Method::Head, "/") => {
            let _ = req.respond(Response::from_string("vulcan is running"));
        }
        (Method::Get, "/.well-known/llm-upstream-status") => reply(req, 200, shared.status()),
        (Method::Get, "/api/version") => reply(req, 200, json!({"version": env!("CARGO_PKG_VERSION")})),
        (Method::Get, "/api/tags") => reply(req, 200, json!({"models": tags()})),
        (Method::Get, "/api/ps") => {
            // what is resident, without waiting for a running generation
            let st = shared.state.try_lock();
            let models: Vec<Value> = match st.as_ref().ok().and_then(|s| s.info.as_ref()) {
                Some(i) => vec![json!({"name": i.name, "model": i.name, "size": i.size, "size_vram": i.vram, "details": i.details})],
                None => vec![],
            };
            reply(req, 200, json!({"models": models}))
        }
        // "decision": POST /v1/systemone answers typed questions (see src/decide.rs)
        (Method::Post, "/api/show") => reply(req, 200, json!({"details": {"format": "gguf"}, "capabilities": ["completion", "decision"]})),
        (Method::Get, "/health" | "/v1/health") => reply(req, 200, json!({"status": "ok"})),
        (Method::Get, "/v1/models" | "/models") => reply(
            req,
            200,
            json!({"object": "list", "data": shared.catalog.list().into_iter()
                .map(|(n, ..)| json!({"id": n, "object": "model", "created": unix_secs(), "owned_by": "vulcan"}))
                .collect::<Vec<_>>()}),
        ),
        (Method::Post, "/v1/chat/completions" | "/chat/completions") => {
            let mut text = String::new();
            if req.as_reader().take(MAX_BODY + 1).read_to_string(&mut text).is_err() || text.len() as u64 > MAX_BODY {
                return oai_error(req, 413, "unreadable or oversized body");
            }
            match serde_json::from_str::<OaiBody>(&text) {
                Ok(b) => openai_chat(req, shared, &path, b),
                Err(e) => oai_error(req, 400, &format!("bad request: {e}")),
            }
        }
        (Method::Post, "/v1/systemone" | "/v1/examples" | "/v1/feedback") => decision_post(req, shared, &path),
        (m @ (Method::Get | Method::Delete), p) if p.starts_with("/v1/decisions") || p.starts_with("/v1/tasks") || matches!(p, "/v1/stats" | "/v1/export") => {
            let method = if *m == Method::Get { "GET" } else { "DELETE" };
            let url = req.url().to_string();
            match crate::decide::get(&shared.decisions, method, &url) {
                Some(Ok(v)) if p == "/v1/export" => {
                    let r = Response::from_string(v["ndjson"].as_str().unwrap_or("")).with_header(header("Content-Type", "application/x-ndjson"));
                    let _ = req.respond(r);
                }
                Some(Ok(v)) => reply(req, 200, v),
                Some(Err((c, e))) => reply(req, c, json!({"error": e})),
                None => reply(req, 404, json!({"error": "not found"})),
            }
        }
        (Method::Post, "/api/generate" | "/api/chat") => {
            let mut text = String::new();
            if req.as_reader().take(MAX_BODY + 1).read_to_string(&mut text).is_err() || text.len() as u64 > MAX_BODY {
                return reply(req, 413, json!({"error": "unreadable or oversized body"}));
            }
            let body: Body = match serde_json::from_str(&text) {
                Ok(b) => b,
                Err(e) => return reply(req, 400, json!({"error": format!("bad request: {e}")})),
            };
            generate(req, shared, &path, body, path == "/api/chat");
        }
        _ => reply(req, 404, json!({"error": "not found"})),
    }
}

/// `/v1/systemone`, `/v1/examples`, `/v1/feedback`.
fn decision_post(mut req: tiny_http::Request, shared: &Shared, path: &str) {
    let mut text = String::new();
    if req.as_reader().take(MAX_BODY + 1).read_to_string(&mut text).is_err() || text.len() as u64 > MAX_BODY {
        return reply(req, 413, json!({"error": "unreadable or oversized body"}));
    }
    let body: Value = match serde_json::from_str(&text) {
        Ok(b) => b,
        Err(e) => {
            let (c, m) = crate::decide::bad_body(e);
            return reply(req, c, json!({"error": m}));
        }
    };
    let out = if path == "/v1/feedback" {
        crate::decide::feedback(&shared.decisions, &body)
    } else {
        match shared.engine(body.get("model").and_then(Value::as_str), "decision", path) {
            Ok((_turn, mut st)) => {
                let State { engine, info, .. } = &mut *st;
                let (engine, name) = (engine.as_mut().expect("loaded"), info.as_ref().expect("loaded").name.clone());
                if path == "/v1/examples" {
                    crate::decide::examples(engine, &name, &shared.decisions, &body)
                } else {
                    crate::decide::decide(engine, &name, &shared.decisions, &body)
                }
            }
            Err(e) => Err(e),
        }
    };
    match out {
        Ok(v) => reply(req, 200, v),
        Err((c, e)) => reply(req, c, json!({"error": e})),
    }
}

fn build(engine: &Engine, body: &Body, chat: bool) -> Result<Request> {
    let tok = &engine.tok;
    let tokens = if chat {
        let msgs: Vec<_> = body.messages.iter().map(|m| Message { role: m.role.clone(), content: m.content.clone() }).collect();
        tok.chat(&msgs)?
    } else if body.raw {
        tok.prompt(&body.prompt)?
    } else {
        let mut msgs = Vec::new();
        if let Some(s) = &body.system {
            msgs.push(Message { role: "system".into(), content: s.clone() });
        }
        msgs.push(Message { role: "user".into(), content: body.prompt.clone() });
        tok.chat(&msgs)?
    };
    let o = &body.options;
    let d = Params::default();
    Ok(Request {
        tokens,
        params: Params {
            temperature: o.temperature.unwrap_or(d.temperature),
            top_k: o.top_k.unwrap_or(d.top_k),
            top_p: o.top_p.unwrap_or(d.top_p),
            min_p: o.min_p.unwrap_or(d.min_p),
            repeat_penalty: o.repeat_penalty.filter(|&p| p > 0.0).unwrap_or(d.repeat_penalty),
            repeat_last_n: o.repeat_last_n.unwrap_or(d.repeat_last_n),
            seed: o.seed,
        },
        max_tokens: o.num_predict.filter(|&n| n >= 0).map(|n| n as usize),
        stop: o.stop.clone(),
    })
}

fn piece(name: &str, chat: bool, text: &str, done: bool) -> Value {
    let mut v = json!({"model": name, "created_at": now(), "done": done});
    if chat {
        v["message"] = json!({"role": "assistant", "content": text});
    } else {
        v["response"] = json!(text);
    }
    v
}

fn finish(v: &mut Value, s: &Stats, total: Instant) {
    v["done_reason"] = json!(s.done_reason);
    v["total_duration"] = json!(total.elapsed().as_nanos() as u64);
    v["load_duration"] = json!(0);
    v["prompt_eval_count"] = json!(s.prompt_tokens - s.cached_tokens);
    v["prompt_eval_duration"] = json!(s.prompt_time.as_nanos() as u64);
    v["eval_count"] = json!(s.gen_tokens);
    v["eval_duration"] = json!(s.gen_time.as_nanos() as u64);
}

/// Wait for a generation's first event: Ok once it runs, else the reply.
fn started(rx: &Receiver<Ev>) -> std::result::Result<(), (u16, String)> {
    match rx.recv() {
        Ok(Ev::Started) => Ok(()),
        Ok(Ev::Rejected(m)) => Err((400, m)),
        Ok(Ev::Failed(m)) => Err((500, m)),
        _ => Err((500, "generation stopped".into())),
    }
}

/// The rest of a generation's events: text to `emit` (false cancels), then
/// the result.
fn drain(rx: Receiver<Ev>, emit: &mut dyn FnMut(&str) -> bool) -> std::result::Result<Stats, String> {
    loop {
        match rx.recv() {
            Ok(Ev::Text(t)) => {
                if !emit(&t) {
                    return Err("cancelled".into());
                }
            }
            Ok(Ev::Done(s)) => return Ok(s),
            Ok(Ev::Failed(m)) => return Err(m),
            Ok(_) | Err(_) => return Err("generation stopped".into()),
        }
    }
}

fn generate(req: tiny_http::Request, shared: &Shared, path: &str, body: Body, chat: bool) {
    let start = Instant::now();
    let kind = if chat { "chat" } else { "completion" };
    // An empty request is Ollama's "load the model" ping.
    if (chat && body.messages.is_empty()) || (!chat && body.prompt.is_empty()) {
        return match shared.engine(body.model.as_deref(), kind, path) {
            Ok((_turn, st)) => {
                let mut v = piece(&st.info.as_ref().expect("loaded").name, chat, "", true);
                v["done_reason"] = json!("load");
                reply(req, 200, v)
            }
            Err((code, msg)) => reply(req, code, json!({"error": msg})),
        };
    }
    let (model, stream) = (body.model.clone(), body.stream.unwrap_or(true));
    let make = Box::new(move |e: &Engine| match build(e, &body, chat) {
        Ok(r) if r.tokens.len() < e.model.n_ctx => Ok(r),
        Ok(r) => Err(format!("prompt is {} tokens but the context holds {}", r.tokens.len(), e.model.n_ctx)),
        Err(e) => Err(format!("{e:#}")),
    });
    let (_turn, rx, name) = match shared.generation(model.as_deref(), kind, path, make) {
        Ok(x) => x,
        Err((code, msg)) => return reply(req, code, json!({"error": msg})),
    };
    if let Err((code, msg)) = started(&rx) {
        return reply(req, code, json!({"error": msg}));
    }

    if !stream {
        let mut all = String::new();
        let result = drain(rx, &mut |t| {
            all.push_str(t);
            true
        });
        return match result {
            Ok(s) => {
                let mut v = piece(&name, chat, &all, true);
                finish(&mut v, &s, start);
                reply(req, 200, v)
            }
            Err(e) => reply(req, 500, json!({"error": e})),
        };
    }

    // tiny_http buffers chunked bodies, so write the stream ourselves and flush
    // every token.
    let mut w = req.into_writer();
    let head = "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
    if w.write_all(head.as_bytes()).is_err() {
        return;
    }
    let mut send = |v: Value| -> bool {
        let line = format!("{v}\n");
        write!(w, "{:x}\r\n{line}\r\n", line.len()).and_then(|_| w.flush()).is_ok()
    };
    let result = drain(rx, &mut |t| send(piece(&name, chat, t, false)));
    match result {
        Ok(s) => {
            let mut v = piece(&name, chat, "", true);
            finish(&mut v, &s, start);
            send(v);
        }
        Err(e) if e == "cancelled" => return,
        Err(e) => {
            send(json!({"error": e}));
        }
    }
    let _ = w.write_all(b"0\r\n\r\n").and_then(|_| w.flush());
}

// ---- OpenAI-compatible chat (the subset llama-server answers without --jinja)

fn unix_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64)
}

fn unix_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs()
}

fn oai_error(req: tiny_http::Request, status: u16, msg: &str) {
    let kind = if status < 500 { "invalid_request_error" } else { "server_error" };
    reply(req, status, json!({"error": {"code": status, "message": msg, "type": kind}}))
}

#[derive(Deserialize)]
#[serde(untagged)]
enum OaiContent {
    Text(String),
    Parts(Vec<Value>),
}

#[derive(Deserialize)]
struct OaiMessage {
    role: String,
    #[serde(default)]
    content: Option<OaiContent>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum OneOrMany {
    One(String),
    Many(Vec<String>),
}

#[derive(Deserialize)]
struct OaiBody {
    model: Option<String>,
    #[serde(default)]
    messages: Vec<OaiMessage>,
    #[serde(default)]
    stream: bool,
    max_tokens: Option<i64>,
    max_completion_tokens: Option<i64>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    min_p: Option<f32>,
    repeat_penalty: Option<f32>,
    seed: Option<u64>,
    stop: Option<OneOrMany>,
    #[serde(default)]
    tools: Vec<Value>,
    response_format: Option<Value>,
}

/// The engine request, or a message saying why the body can't be served.
fn oai_request(engine: &Engine, b: &OaiBody) -> std::result::Result<Request, String> {
    if !b.tools.is_empty() {
        return Err("tools are not supported by this server".into());
    }
    if let Some(f) = &b.response_format
        && f.get("type").and_then(Value::as_str).is_some_and(|t| t != "text")
    {
        return Err("response_format other than text is not supported by this server".into());
    }
    if b.messages.is_empty() {
        return Err("messages must not be empty".into());
    }
    let mut msgs = Vec::with_capacity(b.messages.len());
    for m in &b.messages {
        let role = match m.role.as_str() {
            "developer" => "system",
            r @ ("system" | "user" | "assistant") => r,
            r => return Err(format!("message role '{r}' is not supported")),
        };
        let content = match &m.content {
            None => String::new(),
            Some(OaiContent::Text(t)) => t.clone(),
            Some(OaiContent::Parts(parts)) => {
                let mut t = String::new();
                for p in parts {
                    match (p.get("type").and_then(Value::as_str), p.get("text").and_then(Value::as_str)) {
                        (Some("text"), Some(s)) => t.push_str(s),
                        (kind, _) => return Err(format!("content part '{}' is not supported (text only)", kind.unwrap_or("?"))),
                    }
                }
                t
            }
        };
        msgs.push(Message { role: role.into(), content });
    }
    let tokens = engine.tok.chat(&msgs).map_err(|e| format!("{e:#}"))?;
    if tokens.len() >= engine.model.n_ctx {
        return Err(format!("prompt is {} tokens but the context holds {}", tokens.len(), engine.model.n_ctx));
    }
    let d = Params::default();
    Ok(Request {
        tokens,
        params: Params {
            temperature: b.temperature.unwrap_or(d.temperature),
            top_k: b.top_k.unwrap_or(d.top_k),
            top_p: b.top_p.unwrap_or(d.top_p),
            min_p: b.min_p.unwrap_or(d.min_p),
            repeat_penalty: b.repeat_penalty.filter(|&p| p > 0.0).unwrap_or(d.repeat_penalty),
            seed: b.seed,
            ..d
        },
        max_tokens: b.max_completion_tokens.or(b.max_tokens).filter(|&n| n >= 0).map(|n| n as usize),
        stop: match &b.stop {
            None => vec![],
            Some(OneOrMany::One(s)) => vec![s.clone()],
            Some(OneOrMany::Many(v)) => v.clone(),
        },
    })
}

fn oai_usage(s: &Stats) -> Value {
    json!({"prompt_tokens": s.prompt_tokens, "completion_tokens": s.gen_tokens,
        "total_tokens": s.prompt_tokens + s.gen_tokens,
        "prompt_tokens_details": {"cached_tokens": s.cached_tokens}})
}

fn openai_chat(req: tiny_http::Request, shared: &Shared, path: &str, body: OaiBody) {
    let (model, stream) = (body.model.clone(), body.stream);
    let (_turn, rx, alias) = match shared.generation(model.as_deref(), "chat", path, Box::new(move |e: &Engine| oai_request(e, &body))) {
        Ok(x) => x,
        Err((code, msg)) => return oai_error(req, code, &msg),
    };
    if let Err((code, msg)) = started(&rx) {
        return oai_error(req, code, &msg);
    }
    let created = unix_secs();
    let id = format!("chatcmpl-vulcan-{created}{:06}", SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().subsec_micros());

    if !stream {
        let mut all = String::new();
        let result = drain(rx, &mut |t| {
            all.push_str(t);
            true
        });
        return match result {
            Ok(s) => reply(
                req,
                200,
                json!({"id": id, "object": "chat.completion", "created": created, "model": alias,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": all}, "finish_reason": s.done_reason}],
                    "usage": oai_usage(&s)}),
            ),
            Err(e) => oai_error(req, 500, &e),
        };
    }

    let mut w = req.into_writer();
    let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
    if w.write_all(head.as_bytes()).is_err() {
        return;
    }
    let mut send = |data: &str| -> bool {
        let ev = format!("data: {data}\n\n");
        write!(w, "{:x}\r\n{ev}\r\n", ev.len()).and_then(|_| w.flush()).is_ok()
    };
    let chunk = |delta: Value, finish: Option<&str>| {
        json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": alias,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
    };
    if !send(&chunk(json!({"role": "assistant", "content": ""}), None).to_string()) {
        return;
    }
    let result = drain(rx, &mut |t| send(&chunk(json!({"content": t}), None).to_string()));
    match result {
        Ok(s) => {
            let mut last = chunk(json!({}), Some(s.done_reason));
            last["usage"] = oai_usage(&s);
            send(&last.to_string());
        }
        Err(e) if e == "cancelled" => return,
        Err(e) => {
            send(&json!({"error": {"code": 500, "message": e, "type": "server_error"}}).to_string());
        }
    }
    send("[DONE]");
    let _ = w.write_all(b"0\r\n\r\n").and_then(|_| w.flush());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn origins() {
        assert!(origin_allowed("http://localhost:3000"));
        assert!(origin_allowed("http://127.0.0.1"));
        assert!(!origin_allowed("http://localhost.evil.com"));
        assert!(!origin_allowed("https://example.com"));
        assert!(!origin_allowed("null"));
    }
}
