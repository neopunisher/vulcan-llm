//! CPU sampling: repetition penalty -> temperature -> top-k -> top-p -> min-p.
//!
//! Works straight on the GPU readback: one pass keeps a running top-k, so a
//! 256k vocab costs about one compare per logit instead of a 2 MB candidate Vec.

#[derive(Debug, Clone)]
pub struct Params {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub repeat_last_n: usize,
    pub seed: Option<u64>,
}

impl Default for Params {
    fn default() -> Self {
        Self { temperature: 0.8, top_k: 40, top_p: 0.95, min_p: 0.05, repeat_penalty: 1.0, repeat_last_n: 64, seed: None }
    }
}

pub struct Sampler {
    p: Params,
    state: u64,
}

/// f32::total_cmp's order as a plain integer, so the hot loop compares ints.
#[inline(always)]
fn key(x: f32) -> i32 {
    let b = x.to_bits() as i32;
    b ^ (((b >> 31) as u32) >> 1) as i32
}

/// Descending by value, ties to the lower id.
fn desc(a: &(f32, u32), b: &(f32, u32)) -> std::cmp::Ordering {
    b.0.total_cmp(&a.0).then(a.1.cmp(&b.1))
}

/// The `m` best (key, id) of `logits * scale`, best first, ties to the lower id.
fn top_m(logits: &[f32], scale: f32, m: usize) -> Vec<(i32, u32)> {
    let m = m.min(logits.len());
    let mut top: Vec<(i32, u32)> = logits[..m].iter().enumerate().map(|(i, &l)| (key(l * scale), i as u32)).collect();
    top.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    let mut thresh = top[m - 1].0;
    // Blocks of 16 with a float reject test, which vectorizes. `>=` keeps it
    // conservative (-0.0 vs 0.0); a NaN threshold falls back to the exact test.
    // A later id only enters on a strictly bigger key, so ties go to the lower id.
    const B: usize = 16;
    let mut i = m;
    while i < logits.len() {
        let end = (i + B).min(logits.len());
        let blk = &logits[i..end];
        let tf = f32::from_bits((thresh ^ (((thresh >> 31) as u32) >> 1) as i32) as u32);
        if tf.is_nan() || blk.iter().fold(false, |a, &l| a | (l * scale >= tf)) {
            for (j, &l) in blk.iter().enumerate() {
                let k = key(l * scale);
                if k > thresh {
                    let at = top.partition_point(|x| x.0 >= k);
                    top.pop();
                    top.insert(at, (k, (i + j) as u32));
                    thresh = top[m - 1].0;
                }
            }
        }
        i = end;
    }
    top
}

impl Sampler {
    pub fn new(p: Params) -> Self {
        let state = p.seed.unwrap_or_else(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0x9E3779B97F4A7C15, |d| d.as_nanos() as u64)
        });
        Self { p, state }
    }

    /// splitmix64, uniform in [0, 1)
    fn rand(&mut self) -> f32 {
        self.state = self.state.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^= z >> 31;
        (z >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Pick the next token; the model's logits are `logits[i] * scale`.
    pub fn sample(&mut self, logits: &[f32], scale: f32, history: &[u32]) -> u32 {
        let n = logits.len();
        if n == 0 {
            return 0;
        }
        let rp = self.p.repeat_penalty;
        let mut seen: Vec<u32> = Vec::new();
        if rp != 1.0 {
            let recent = &history[history.len().saturating_sub(self.p.repeat_last_n)..];
            seen = recent.iter().copied().filter(|&t| (t as usize) < n).collect();
            seen.sort_unstable();
            seen.dedup();
        }
        let value = |t: u32| {
            let l = logits[t as usize] * scale;
            match seen.binary_search(&t) {
                Ok(_) if l > 0.0 => l / rp,
                Ok(_) => l * rp,
                Err(_) => l,
            }
        };
        let k = if self.p.temperature <= 0.0 { 1 } else if self.p.top_k == 0 { n } else { self.p.top_k.min(n) };
        let mut c: Vec<(f32, u32)> = if k == n {
            (0..n as u32).map(|t| (value(t), t)).collect()
        } else {
            // The penalty only moves the penalized ids, so the true top k lies in
            // the unpenalized top k + |seen| plus the penalized ids themselves.
            let mut c: Vec<(f32, u32)> = top_m(logits, scale, k + seen.len())
                .into_iter()
                .filter(|x| seen.binary_search(&x.1).is_err())
                .map(|x| (logits[x.1 as usize] * scale, x.1))
                .collect();
            c.extend(seen.iter().map(|&t| (value(t), t)));
            c
        };
        if k < c.len() {
            c.select_nth_unstable_by(k - 1, desc);
            c.truncate(k);
        }
        c.sort_unstable_by(desc);
        if self.p.temperature <= 0.0 {
            return c[0].1;
        }
        let max = c[0].0;
        let mut probs: Vec<f32> = c.iter().map(|x| ((x.0 - max) / self.p.temperature).exp()).collect();
        let total: f32 = probs.iter().sum();
        let mut n = probs.len();
        let mut cum = 0.0;
        for (i, p) in probs.iter().enumerate() {
            cum += p / total;
            // min_p is relative to the most likely token, whose weight is 1
            if *p < self.p.min_p && i > 0 {
                n = i;
                break;
            }
            if cum >= self.p.top_p {
                n = i + 1;
                break;
            }
        }
        probs.truncate(n);
        let mut x = self.rand() * probs.iter().sum::<f32>();
        for (i, p) in probs.iter().enumerate() {
            x -= p;
            if x <= 0.0 {
                return c[i].1;
            }
        }
        c[n - 1].1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The sampler before the single-pass rewrite (full-vocab Vec + select_nth
    /// over logits that eval had already copied and scaled), kept as the
    /// reference: the new one must pick exactly the same ids.
    struct Old {
        p: Params,
        state: u64,
    }

    impl Old {
        fn rand(&mut self) -> f32 {
            self.state = self.state.wrapping_add(0x9E3779B97F4A7C15);
            let mut z = self.state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
            z ^= z >> 31;
            (z >> 40) as f32 / (1u64 << 24) as f32
        }

        fn sample(&mut self, logits: &mut [f32], history: &[u32]) -> u32 {
            if self.p.repeat_penalty != 1.0 {
                let recent = &history[history.len().saturating_sub(self.p.repeat_last_n)..];
                let mut seen = recent.to_vec();
                seen.sort_unstable();
                seen.dedup();
                for t in seen {
                    if let Some(l) = logits.get_mut(t as usize) {
                        *l = if *l > 0.0 { *l / self.p.repeat_penalty } else { *l * self.p.repeat_penalty };
                    }
                }
            }
            let mut c: Vec<(f32, u32)> = logits.iter().enumerate().map(|(i, &l)| (l, i as u32)).collect();
            if self.p.temperature <= 0.0 {
                return c.iter().min_by(|a, b| desc(a, b)).map_or(0, |x| x.1);
            }
            let k = if self.p.top_k == 0 { c.len() } else { self.p.top_k.min(c.len()) };
            if k < c.len() {
                c.select_nth_unstable_by(k - 1, desc);
                c.truncate(k);
            }
            c.sort_unstable_by(desc);
            let max = c[0].0;
            let mut probs: Vec<f32> = c.iter().map(|x| ((x.0 - max) / self.p.temperature).exp()).collect();
            let total: f32 = probs.iter().sum();
            let mut n = probs.len();
            let mut cum = 0.0;
            for (i, p) in probs.iter().enumerate() {
                cum += p / total;
                if *p < self.p.min_p && i > 0 {
                    n = i;
                    break;
                }
                if cum >= self.p.top_p {
                    n = i + 1;
                    break;
                }
            }
            probs.truncate(n);
            let mut x = self.rand() * probs.iter().sum::<f32>();
            for (i, p) in probs.iter().enumerate() {
                x -= p;
                if x <= 0.0 {
                    return c[i].1;
                }
            }
            c[n - 1].1
        }
    }

    /// Test-only xorshift, so the logits don't share the sampler's rng.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn f(&mut self) -> f32 {
            (self.next() >> 40) as f32 / (1u64 << 24) as f32
        }
    }

    fn logits(r: &mut Rng, n: usize, style: u64) -> Vec<f32> {
        (0..n)
            .map(|_| match style {
                // coarse steps: many exact ties, plus signed zeros
                0 => {
                    let v = ((r.f() * 16.0).floor() - 8.0) * 0.5;
                    if r.next() % 7 == 0 { if r.next() & 1 == 0 { 0.0 } else { -0.0 } } else { v }
                }
                // peaked, model-like: a few far-ahead logits
                1 => r.f() * 6.0 - 3.0 + if r.next() % 1000 == 0 { 12.0 } else { 0.0 },
                _ => (r.f() - 0.5) * 40.0,
            })
            .collect()
    }

    #[test]
    fn greedy_and_top_k() {
        let logits = vec![0.0, 3.0, 1.0, 2.0];
        let mut g = Sampler::new(Params { temperature: 0.0, ..Default::default() });
        assert_eq!(g.sample(&logits, 1.0, &[]), 1);
        let mut s = Sampler::new(Params { top_k: 2, top_p: 1.0, min_p: 0.0, seed: Some(1), ..Default::default() });
        for _ in 0..200 {
            assert!([1, 3].contains(&s.sample(&logits, 1.0, &[])));
        }
    }

    #[test]
    fn matches_reference() {
        let mut r = Rng(0x2545F4914F6CDD1D);
        let mut calls = 0u64;
        for &n in &[1usize, 7, 40, 41, 1000, 4097, 32000, 151_936, 262_144] {
            for style in 0..3 {
                let raw = logits(&mut r, n, style);
                for &scale in &[1.0f32, 1.0 / 7.83] {
                    let scaled: Vec<f32> = raw.iter().map(|&l| l * scale).collect();
                    let history: Vec<u32> = (0..80).map(|_| (r.next() % (n as u64 + 3)) as u32).collect();
                    for &rp in &[1.0f32, 1.1, 0.9] {
                        for &temp in &[0.0f32, 0.8, 1.5] {
                            for &top_k in &[0usize, 1, 40] {
                                if top_k == 0 && n > 40_000 && style != 0 {
                                    continue; // the full-vocab path, covered on the smaller vocabs
                                }
                                for &(top_p, min_p) in &[(1.0f32, 0.0f32), (0.95, 0.05), (0.5, 0.0), (1.0, 0.2)] {
                                    let p = Params { temperature: temp, top_k, top_p, min_p, repeat_penalty: rp, repeat_last_n: 64, seed: Some(calls) };
                                    let mut old = Old { p: p.clone(), state: calls };
                                    let mut new = Sampler::new(p);
                                    for step in 0..3 {
                                        let h = &history[..history.len() - step * 5];
                                        let want = old.sample(&mut scaled.clone(), h);
                                        let got = new.sample(&raw, scale, h);
                                        assert_eq!(got, want, "n {n} style {style} scale {scale} rp {rp} temp {temp} k {top_k} p {top_p} min {min_p} step {step}");
                                        calls += 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(calls > 5000);
    }

    /// Microbenchmark on a 262144 vocab: `cargo test --release sample_speed -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn sample_speed() {
        let mut r = Rng(7);
        let raw = logits(&mut r, 262_144, 1);
        let history: Vec<u32> = (0..600).map(|_| (r.next() % 262_144) as u32).collect();
        for (name, p) in [
            ("greedy", Params { temperature: 0.0, ..Default::default() }),
            ("t0.8 k40 (default)", Params { seed: Some(1), ..Default::default() }),
            ("k40 + rep 1.1", Params { seed: Some(1), repeat_penalty: 1.1, ..Default::default() }),
        ] {
            let iters = 300;
            let mut old = Old { p: p.clone(), state: 1 };
            let mut new = Sampler::new(p);
            let (mut t_old, mut t_new) = (0.0, 0.0);
            for _ in 0..iters {
                let t = std::time::Instant::now();
                let mut l: Vec<f32> = raw.iter().map(|&x| x * 1.0).collect(); // eval's old per-token copy
                std::hint::black_box(old.sample(&mut l, &history));
                t_old += t.elapsed().as_secs_f64();
                let t = std::time::Instant::now();
                std::hint::black_box(new.sample(std::hint::black_box(&raw), 1.0, &history));
                t_new += t.elapsed().as_secs_f64();
            }
            let us = |t: f64| t * 1e6 / iters as f64;
            println!("{name:>20}: old (copy + sample) {:7.1} us   new {:7.1} us", us(t_old), us(t_new));
        }
    }
}
