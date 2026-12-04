//! CPU sampling: repetition penalty -> temperature -> top-k -> top-p -> min-p.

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

    pub fn sample(&mut self, logits: &mut [f32], history: &[u32]) -> u32 {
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
        if self.p.temperature <= 0.0 {
            // the highest logit, the lowest id among equals
            let mut best = 0;
            for (i, l) in logits.iter().enumerate() {
                if l.total_cmp(&logits[best]).is_gt() {
                    best = i;
                }
            }
            return best as u32;
        }
        let desc = |a: &(f32, u32), b: &(f32, u32)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
        let mut c: Vec<(f32, u32)> = logits.iter().enumerate().map(|(i, &l)| (l, i as u32)).collect();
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

    #[test]
    fn greedy_and_top_k() {
        let mut logits = vec![0.0, 3.0, 1.0, 2.0];
        let mut g = Sampler::new(Params { temperature: 0.0, ..Default::default() });
        assert_eq!(g.sample(&mut logits, &[]), 1);
        let mut s = Sampler::new(Params { top_k: 2, top_p: 1.0, min_p: 0.0, seed: Some(1), ..Default::default() });
        for _ in 0..200 {
            assert!([1, 3].contains(&s.sample(&mut logits, &[])));
        }
    }
}
