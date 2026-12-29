//! SS4 Kestrel Forest heightfield, road centreline, pools, surfaces, and deterministic prop layout.
//! Reference: `reference/game/src/stage.ts`

use bevy::prelude::*;
use std::cmp::Ordering;

use crate::types::{
    PaceNote, PropKind, RoadPoint, StageMetrics, StageProp, SurfaceSample, WaterPool,
    STAGE_CREST_S, STAGE_FILM_START_S, STAGE_HAIRPIN_LEFT_S, STAGE_HAIRPIN_RIGHT_S,
    STAGE_HALF_WIDTH, STAGE_JUNCTION_S, STAGE_KM7_S, STAGE_LENGTH_FINISH_S, STAGE_MAX_S,
    STAGE_MIN_S, STAGE_SPLASH_S, STAGE_SPLITS_S, STAGE_STOP_S,
};

const RATE: usize = 4;
const MIN_I: i32 = -60;
const MAX_I: i32 = 3950;
const COUNT: usize = ((MAX_I - MIN_I) as usize) * RATE + 2;
const SPEED_LEN: usize = (MAX_I - MIN_I) as usize + 1;

/// Approach corners leading into the film road.
/// `(station, signed heading change in radians, radius in metres, pace call)`
const APPROACH: [(f64, f64, f64, &str); 16] = [
    (140.0, 0.62, 112.0, "5 RIGHT"),
    (318.0, -1.28, 48.0, "3 LEFT"),
    (448.0, 0.57, 72.0, "4 RIGHT"),
    (612.0, -0.85, 60.0, "4 LEFT"),
    (756.0, 1.32, 43.0, "3 RIGHT · DON'T CUT"),
    (884.0, 0.4, 110.0, "5 RIGHT"),
    (1024.0, -0.56, 55.0, "4 LEFT"),
    (STAGE_HAIRPIN_LEFT_S, -2.45, 19.0, "HAIRPIN LEFT"),
    (1284.0, -0.34, 101.0, "5 LEFT"),
    (1450.0, 1.03, 64.0, "4 RIGHT"),
    (1580.0, -1.21, 48.0, "3 LEFT"),
    (1744.0, 1.45, 53.0, "3 RIGHT LONG"),
    (1962.0, -1.2, 47.0, "3 LEFT · DON'T CUT"),
    (2078.0, 0.81, 80.0, "4 RIGHT"),
    (2240.0, -0.35, 89.0, "5 LEFT"),
    (2390.0, 0.53, 44.0, "3 RIGHT"),
];

#[inline]
pub fn sq(v: f64) -> f64 {
    v * v
}

#[inline]
pub fn bell(v: f64) -> f64 {
    (-v * v).exp()
}

#[inline]
pub fn mix(a: f64, b: f64, f: f64) -> f64 {
    a + (b - a) * f
}

#[inline]
pub fn clamp(x: f64, lo: f64, hi: f64) -> f64 {
    hi.min(lo.max(x))
}

#[inline]
pub fn ease(a: f64, b: f64, x: f64) -> f64 {
    let u = clamp((x - a) / (b - a), 0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

#[inline]
fn js_sign(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

/// Exact port of `stage.ts` / `src/road.cuh` wrapping 32-bit integer hash.
#[inline]
pub fn hash_i32(x: i32, y: i32) -> f64 {
    let mut q = (x as u32)
        .wrapping_mul(0x9e37_79b9)
        .wrapping_add((y as u32).wrapping_mul(0x85eb_ca6b));
    q = (q ^ (q >> 16)).wrapping_mul(0x7feb_352d);
    q ^= q >> 16;
    (q >> 8) as f64 / 16_777_216.0
}

#[inline]
pub fn hash(x: f64, y: f64) -> f64 {
    hash_i32(x as i32, y as i32)
}

#[inline]
pub fn noise(x: f64, y: f64) -> f64 {
    let i = x.floor();
    let j = y.floor();
    let u = ease(0.0, 1.0, x - i);
    let v = ease(0.0, 1.0, y - j);
    let ii = i as i32;
    let jj = j as i32;
    mix(
        mix(hash_i32(ii, jj), hash_i32(ii + 1, jj), u),
        mix(hash_i32(ii, jj + 1), hash_i32(ii + 1, jj + 1), u),
        v,
    )
}

#[inline]
pub fn rut(s: f64, d: f64) -> f64 {
    let side = if d < 0.0 { -1.0 } else { 1.0 };
    let drift =
        0.063 * (0.27 * s).sin() + 0.106 * (0.084 * s).sin() + 0.127 * (noise(27.0, 0.36 * s) - 0.5);
    let lane = 0.757 + drift * side + 0.112 * (noise(52.4 * side, s * 0.342) - 0.5);
    let width = noise(5.73 * side, 0.287 * s);
    ease(0.172 + 0.116 * width, 0.033 + 0.034 * width, (d.abs() - lane).abs())
        * (0.67 + 0.33 * ease(0.14, 0.74, width))
}

pub fn heading(s: f64) -> f64 {
    let mut yaw = 0.0;
    for &(centre, delta, radius, _) in &APPROACH {
        let half = delta.abs() * radius / 2.0;
        let ramp = (half * 0.8).min(13.0);
        let q = s - centre;
        if q <= -half - ramp / 2.0 {
            break;
        }
        if q >= half + ramp / 2.0 {
            yaw += delta;
            continue;
        }
        let u = q.abs();
        let turn = if u < half - ramp / 2.0 {
            u
        } else {
            half - sq(half + ramp / 2.0 - u) / (2.0 * ramp)
        };
        yaw += delta * (0.5 + js_sign(q) * turn / (2.0 * half));
    }

    // Last 1280 m from the hero shot (`src/drive.hpp`): right hairpin,
    // 7 m spirals, woodland slalom, crest, and exit straight.
    let q = s - STAGE_HAIRPIN_RIGHT_S;
    let r = q.abs();
    let f = s - STAGE_FILM_START_S;
    let angle = if r < 14.0 {
        r
    } else if r < 21.0 {
        17.5 - sq(21.0 - r) / 14.0
    } else {
        17.5
    };
    let k = ease(-50.0, 0.0, f)
        * ease(20.0, 69.0, r)
        * ease(0.0, 55.0, STAGE_CREST_S - s)
        * (1.0 - 0.3 * ease(500.0, 570.0, f) * ease(960.0, 900.0, f));
    yaw + 1.19
        + js_sign(q) * angle * 0.068
        + k * (0.188 * (f * 0.035 - 0.65).sin()
            + 0.042 * (f * 0.057 + 0.34).sin()
            + 0.072 * (f * 0.018).sin())
}

pub fn elevation(s: f64) -> f64 {
    let f = s - STAGE_FILM_START_S;
    let rolling =
        0.23 * (f * 0.034).sin() + 0.39 * (f * 0.017 + 1.1).sin() + 0.086 * (f * 0.073).sin();
    let early = ease(0.0, 95.0, s)
        * ease(STAGE_FILM_START_S, STAGE_FILM_START_S - 360.0, s)
        * (5.8 * (0.006 * s - 1.0).sin()
            + 2.6 * (0.011 * s + 0.9).sin()
            - 1.2 * bell((s - STAGE_SPLASH_S) / 38.0));
    // Cubic crown and tangent slopes derived from the film's lift and landing stations.
    let r = (s - STAGE_CREST_S).abs();
    let half = 8.084;
    let slope = 0.5 * 9.81 * 0.47 / 34.4;
    let mut hill = slope * (24.0 + half / 3.0);
    if r < half {
        hill -= slope * r.powi(3) / (3.0 * half * half);
    } else if r < half + 12.0 {
        hill -= slope * (half / 3.0 + r - half);
    } else {
        hill = slope * sq((half + 36.0 - r).max(0.0)) / 48.0;
    }
    rolling + early + hill
}

pub fn bank(s: f64) -> f64 {
    let f = s - STAGE_FILM_START_S;
    0.008 * (0.045 * f).sin()
        + 0.004 * (0.12 * f).sin()
        + 0.024
            * (bell((s - STAGE_HAIRPIN_RIGHT_S) / 22.0)
                - bell((s - STAGE_HAIRPIN_LEFT_S) / 22.0))
}

#[derive(Resource, Debug, Clone)]
pub struct Stage {
    pub min: f64,
    pub max: f64,
    pub length: f64,
    pub finish: f64,
    pub stop: f64,
    pub half_width: f64,
    pub km: f64,
    pub junction: f64,
    pub hairpin: f64,
    pub left_hairpin: f64,
    pub splash: f64,
    pub crest: f64,
    pub splits: [f64; 2],
    pub notes: Vec<PaceNote>,
    pub props: Vec<StageProp>,
    pub pools: Vec<WaterPool>,
    xs: Vec<f64>,
    ys: Vec<f64>,
    zs: Vec<f64>,
    angles: Vec<f64>,
    speeds: Vec<f32>,
}

impl Default for Stage {
    fn default() -> Self {
        Self::new()
    }
}

impl Stage {
    pub fn new() -> Self {
        let pools = vec![
            WaterPool { s: 75.0, d: 0.93, rx: 0.52, rz: 3.9 },
            WaterPool { s: 226.0, d: -1.12, rx: 0.66, rz: 5.2 },
            WaterPool { s: 497.0, d: 1.51, rx: 0.95, rz: 5.8 },
            WaterPool { s: 670.0, d: -0.65, rx: 0.52, rz: 3.4 },
            WaterPool { s: 826.0, d: 0.86, rx: 0.45, rz: 5.1 },
            WaterPool { s: 1095.0, d: -1.5, rx: 0.74, rz: 3.2 },
            WaterPool { s: 1352.0, d: 1.23, rx: 0.67, rz: 3.3 },
            WaterPool { s: 1650.0, d: -0.9, rx: 0.68, rz: 3.1 },
            WaterPool { s: STAGE_SPLASH_S, d: -0.07, rx: 3.72, rz: 5.25 },
            WaterPool { s: 2010.0, d: 1.34, rx: 0.8, rz: 4.8 },
            WaterPool { s: 2330.0, d: -0.69, rx: 0.59, rz: 3.6 },
            WaterPool { s: 2519.0, d: 0.94, rx: 0.61, rz: 4.3 },
            WaterPool { s: 2698.0, d: -1.1, rx: 0.84, rz: 4.3 },
            WaterPool { s: 2985.0, d: -1.3, rx: 0.66, rz: 4.9 },
            WaterPool { s: 3160.0, d: 0.94, rx: 0.59, rz: 3.5 },
            WaterPool { s: 3403.0, d: -1.3, rx: 0.81, rz: 4.4 },
            WaterPool { s: 3690.0, d: 1.1, rx: 0.68, rz: 3.7 },
        ];

        let mut xs = vec![0.0; COUNT];
        let mut ys = vec![0.0; COUNT];
        let mut zs = vec![0.0; COUNT];
        let mut angles = vec![0.0; COUNT];

        let rate_f = RATE as f64;
        let mut x = 0.0;
        let mut z = -STAGE_MIN_S;
        for i in 0..COUNT {
            let s = STAGE_MIN_S + (i as f64) / rate_f;
            xs[i] = x;
            ys[i] = elevation(s);
            zs[i] = z;
            angles[i] = heading(s);
            let a = heading(s + 0.5 / rate_f);
            x += a.sin() / rate_f;
            z -= a.cos() / rate_f;
        }

        let mut stage = Self {
            min: STAGE_MIN_S,
            max: STAGE_MAX_S,
            length: STAGE_LENGTH_FINISH_S,
            finish: STAGE_LENGTH_FINISH_S,
            stop: STAGE_STOP_S,
            half_width: STAGE_HALF_WIDTH,
            km: STAGE_KM7_S,
            junction: STAGE_JUNCTION_S,
            hairpin: STAGE_HAIRPIN_RIGHT_S,
            left_hairpin: STAGE_HAIRPIN_LEFT_S,
            splash: STAGE_SPLASH_S,
            crest: STAGE_CREST_S,
            splits: STAGE_SPLITS_S,
            notes: Vec::new(),
            props: Vec::new(),
            pools,
            xs,
            ys,
            zs,
            angles,
            speeds: vec![0.0; SPEED_LEN],
        };

        // Advisory pace envelope (backwards braking pass).
        let mut v = 35.0_f64;
        for s_i in (MIN_I..=MAX_I).rev() {
            let k = stage.curve(s_i as f64).abs();
            v = 35.0_f64
                .min((5.25 / k.max(0.001)).sqrt())
                .min((v * v + 2.0 * 4.1).sqrt());
            stage.speeds[(s_i - MIN_I) as usize] = v as f32;
        }

        let mut push_note = |s: f64, text: &str, speed: Option<f64>| {
            let spd = speed.unwrap_or_else(|| stage.speed(s));
            stage.notes.push(PaceNote {
                s,
                text: text.to_string(),
                speed: spd,
            });
        };

        for &(s, _, _, text) in &APPROACH {
            push_note(s, text, None);
        }
        push_note(STAGE_SPLASH_S, "WATER SPLASH", Some(22.0));
        push_note(2516.0, "6 RIGHT", None);
        push_note(STAGE_JUNCTION_S, "KEEP RIGHT", None);
        push_note(2640.0, "6 LEFT", None);
        push_note(STAGE_HAIRPIN_RIGHT_S, "HAIRPIN RIGHT", None);
        push_note(2879.0, "5 RIGHT", None);
        push_note(2979.0, "5 LEFT", None);
        push_note(3054.0, "6 RIGHT", None);
        push_note(3141.0, "6 LEFT", None);
        push_note(3248.0, "6 RIGHT", None);
        push_note(3321.0, "5 LEFT", None);
        push_note(3415.0, "6 RIGHT", None);
        push_note(3510.0, "6 LEFT", None);
        push_note(STAGE_CREST_S, "CREST · FLAT", None);
        push_note(STAGE_LENGTH_FINISH_S, "FLYING FINISH", None);
        push_note(STAGE_STOP_S, "STOP CONTROL", Some(0.0));
        stage
            .notes
            .sort_by(|a, b| a.s.partial_cmp(&b.s).unwrap_or(Ordering::Equal));

        stage.build_furniture();
        stage
    }

    #[inline]
    fn sample(values: &[f64], s: f64) -> f64 {
        let q = clamp((s - STAGE_MIN_S) * (RATE as f64), 0.0, (COUNT - 2) as f64);
        let i = q.floor() as usize;
        mix(values[i], values[i + 1], q - (i as f64))
    }

    #[inline]
    pub fn heading(&self, s: f64) -> f64 {
        heading(s)
    }

    #[inline]
    pub fn elevation(&self, s: f64) -> f64 {
        elevation(s)
    }

    #[inline]
    pub fn bank(&self, s: f64) -> f64 {
        bank(s)
    }

    #[inline]
    pub fn curve(&self, s: f64) -> f64 {
        Self::sample(&self.angles, s + 0.5) - Self::sample(&self.angles, s - 0.5)
    }

    #[inline]
    pub fn speed(&self, s: f64) -> f64 {
        let idx = clamp(s.floor() - STAGE_MIN_S, 0.0, (SPEED_LEN - 1) as f64) as usize;
        self.speeds[idx] as f64
    }

    pub fn note(&self, s: f64) -> Option<&PaceNote> {
        self.notes.iter().find(|n| n.s >= s)
    }

    pub fn furniture(&self) -> &[StageProp] {
        &self.props
    }

    pub fn point(&self, s: f64, d: f64) -> RoadPoint {
        let yaw = Self::sample(&self.angles, s);
        let x = Self::sample(&self.xs, s) + yaw.cos() * d;
        let z = Self::sample(&self.zs, s) + yaw.sin() * d;
        let y = self.height(s, d);
        let grade = (Self::sample(&self.ys, s + 0.5) - Self::sample(&self.ys, s - 0.5)).atan();
        RoadPoint {
            x,
            y,
            z,
            yaw,
            s,
            d,
            grade,
            curve: self.curve(s),
        }
    }

    /// Project a world-space contact `(x, z)` onto the local road frame `(s, d)`.
    pub fn project(&self, x: f64, z: f64, hint: f64) -> (f64, f64) {
        let mut s = hint;
        for i in 0.. {
            let yaw = Self::sample(&self.angles, s);
            let dx = x - Self::sample(&self.xs, s);
            let dz = z - Self::sample(&self.zs, s);
            let c = yaw.cos();
            let t = yaw.sin();
            let along = dx * t - dz * c;
            let d = dx * c + dz * t;
            if i == 3 || along.abs() < 0.0001 {
                return (s, d);
            }
            let step = clamp(along / (1.0 - self.curve(s) * d).max(0.32), -5.0, 5.0);
            s = clamp(s + step, STAGE_MIN_S, STAGE_MAX_S);
        }
        unreachable!()
    }

    /// Fold in the terrain on the inside leg before the normal lines cross.
    pub fn extent(&self, s: f64, side: f64) -> f64 {
        let a = if side > 0.0 {
            STAGE_HAIRPIN_RIGHT_S
        } else {
            STAGE_HAIRPIN_LEFT_S
        };
        let mut limit = (if side > 0.0 { 13.0 } else { 16.0 }) + 0.38 * ((s - a).abs() - 22.0).max(0.0);
        for &(apex, angle, radius, _) in &APPROACH {
            if side * angle <= 0.0 || radius > 70.0 || apex == STAGE_HAIRPIN_LEFT_S {
                continue;
            }
            limit = limit.min(
                radius - 4.0 + 0.45 * ((s - apex).abs() - radius * angle.abs() * 0.5 - 7.0).max(0.0),
            );
        }
        limit.min(65.0)
    }

    #[inline]
    pub fn cut(&self, s: f64, side: f64) -> f64 {
        let apex = if side < 0.0 {
            STAGE_HAIRPIN_LEFT_S
        } else {
            STAGE_HAIRPIN_RIGHT_S
        };
        ease(16.0, 6.0, (s - apex).abs())
    }

    pub fn edge(&self, s: f64, side: f64) -> f64 {
        let f = s - STAGE_FILM_START_S;
        let q = if side > 0.0 { 13.56 } else { -9.41 };
        let ragged = 0.06 * (2.0 * noise(q, f * 1.3) - 1.0)
            + 0.17 * (2.0 * noise(q, f * 0.13) - 1.0)
            + 0.07 * (2.0 * noise(q, f * 0.043) - 1.0);
        let spall = ease(0.61, 0.96, noise(q + 19.5, 1.49 * f));
        let cut = self.cut(s, side);
        self.half_width + ragged - 1.46 * cut - 0.12 * spall * (1.0 - cut)
    }

    pub fn apron(&self, s: f64, d: f64) -> f64 {
        if d >= 0.0 {
            return 0.0;
        }
        let f = s - self.junction;
        let branch = ease(5.7, 2.75, (-d - 6.58 - 0.39 * f).abs());
        let flare = ease(12.0, 7.5, (f + 1.1).abs()) * ease(13.0, 8.7, -d);
        (branch * ease(-12.0, -3.0, f) * ease(43.0, 33.0, f)).max(flare)
    }

    pub fn height(&self, s: f64, d: f64) -> f64 {
        let a = d.abs();
        let f = s - STAGE_FILM_START_S;
        let side = if d < 0.0 { -1.0 } else { 1.0 };
        let level = Self::sample(&self.ys, s);
        let b = bank(s);
        let rough = noise(1.3 * d + 0.4, f * 0.76) - 0.5;
        let lane = if a < 1.5 { rut(f, d) } else { 0.0 };
        let crown = -0.0105 * (7.84_f64).min(d * d) - 0.34 * b * d;
        let bed = crown
            - lane * (0.009 + 0.009 * noise(1.21 * d + 97.0, f * 0.392))
            + 0.003 * lane * (1.0 - lane)
            + 0.009 * rough;
        if a < 2.4 {
            return level + bed;
        }
        let open = self.cut(s, side).max(self.apron(s, d));
        let ditch = -0.32 * bell((a - 4.13) / 0.65);
        let rise = ease(4.3, 10.0, a)
            * (0.66
                + 1.54 * (noise(side * 101.0 + 0.104 * a, 0.029 * f) - 0.5)
                + 0.54 * (0.013 * f + 1.42 * side).sin());
        let hill = (1.0 - open) * (ditch + rise + 0.28 * (noise(0.54 * d, 0.56 * f) - 0.5));
        let verge = -0.082 + 0.036 * rough + hill;
        level + mix(bed, verge, ease(2.4, 3.55, a))
    }

    pub fn surface(&self, s: f64, d: f64, rain: f64) -> SurfaceSample {
        let a = d.abs();
        let cut = self.cut(s, d);
        let edge = self.edge(s, d);
        let apron = self.apron(s, d);
        let mud = ease(3.1, 3.95, a) * (1.0 - cut * ease(4.85, 3.6, a)) * (1.0 - apron);
        let gravel = ease(edge - 0.09, edge + 0.11, a) * (1.0 - mud);
        let mut pool = 0.0_f64;
        for p in &self.pools {
            if (s - p.s).abs() > p.rz {
                continue;
            }
            let r2 = sq((s - p.s) / p.rz) + sq((d - p.d) / p.rx);
            pool = pool.max(ease(1.0, 0.38, r2));
        }
        let puddle = rain * pool;
        let water = rain
            * pool.max(0.22 + 0.28 * noise(0.53 * d, 0.21 * s) + 0.36 * rut(s - STAGE_FILM_START_S, d));
        let asphalt = 1.12 - 0.23 * rain - 0.06 * water - 0.2 * puddle;
        let grip = mix(mix(asphalt, 0.83 - 0.13 * rain, gravel), 0.53 - 0.19 * rain, mud);
        SurfaceSample {
            water,
            gravel,
            mud,
            grip,
            puddle,
        }
    }

    pub fn metrics(&self) -> StageMetrics {
        StageMetrics {
            length: self.length,
            stop: self.stop,
            half_width: self.half_width,
            splits: self.splits.to_vec(),
            notes: self.notes.clone(),
            km: self.km,
            junction: self.junction,
            hairpin: self.hairpin,
            left_hairpin: self.left_hairpin,
            splash: self.splash,
            crest: self.crest,
        }
    }

    fn build_furniture(&mut self) {
        let mut props = Vec::new();
        let mut add = |stage: &Stage, kind: PropKind, s: f64, d: f64, radius: f64, scale: f64| {
            props.push(StageProp {
                point: stage.point(s, d),
                kind,
                id: props.len(),
                radius,
                scale,
            });
        };

        add(self, PropKind::Start, 0.0, 0.0, 0.0, 1.0);
        add(self, PropKind::Finish, self.finish, 0.0, 0.0, 1.0);
        add(self, PropKind::Stop, self.stop, 0.0, 0.0, 1.0);
        for &s in &self.splits {
            add(self, PropKind::Split, s, 0.0, 0.0, 1.0);
        }
        add(self, PropKind::Km, self.km, 3.28, 0.16, 1.0);
        add(self, PropKind::Arrow, self.junction + 4.4, -3.15, 0.18, 1.0);
        add(self, PropKind::Arrow, self.hairpin - 21.3, -3.35, 0.18, 1.0);
        add(self, PropKind::Gate, self.junction, -6.8, 0.7, 1.0);

        for &side in &[-1.0_f64, 1.0_f64] {
            let side_i = side as i32;
            let mut s = 18.0_f64;
            while s < self.stop + 20.0 {
                if !((s - self.junction).abs() < 10.0
                    || (s - self.km).abs() < 5.0
                    || (s - self.hairpin).abs() < 30.0
                    || (s - self.left_hairpin).abs() < 30.0)
                {
                    let d = side * (self.edge(s, side) + 0.42 + hash_i32(s.floor() as i32, 33) * 0.22);
                    add(self, PropKind::Post, s, d, 0.074, 1.0);
                }
                s += 18.0 + 15.0 * hash_i32(s.floor() as i32, side_i);
            }

            let mut s = self.min;
            while s < self.max {
                let d = side * (5.55 + 4.8 * hash_i32(s.floor() as i32, side_i.wrapping_mul(37)));
                if !(self.apron(s, d) > 0.01 || s.abs() < 12.0 || (s - self.stop).abs() < 10.0) {
                    let scale = 0.72 + 0.58 * hash_i32(s.floor() as i32, side_i.wrapping_mul(11));
                    add(self, PropKind::Tree, s, d, 0.245 * scale, scale);
                }
                s += 2.25 + hash_i32(s.floor() as i32, side_i.wrapping_mul(19)) * 4.05;
            }

            let apex = if side < 0.0 { self.hairpin } else { self.left_hairpin };
            for j in -3..=3 {
                if side < 0.0 && j == -3 {
                    continue;
                }
                add(self, PropKind::Post, apex + (j as f64) * 7.6, side * 3.12, 0.074, 1.0);
            }
        }

        props.sort_by(|a, b| a.point.s.partial_cmp(&b.point.s).unwrap_or(Ordering::Equal));
        for (i, prop) in props.iter_mut().enumerate() {
            prop.id = i;
        }
        self.props = props;
    }
}

pub struct StagePlugin;

impl Plugin for StagePlugin {
    fn build(&self, app: &mut App) {
        let stage = Stage::new();
        let metrics = stage.metrics();
        app.insert_resource(stage).insert_resource(metrics);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;
    use std::collections::BTreeMap;

    fn load_oracle() -> Value {
        let raw = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tools/math_oracle.json"))
            .expect("tools/math_oracle.json must exist");
        serde_json::from_str(&raw).expect("valid math_oracle.json")
    }

    fn assert_close(actual: f64, expected: f64, tol: f64, ctx: &str) {
        let diff = (actual - expected).abs();
        assert!(
            diff <= tol,
            "{ctx}: actual={actual:.12} expected={expected:.12} diff={diff:.3e} > tol={tol:.3e}"
        );
    }

    #[test]
    fn stage_matches_math_oracle() {
        let oracle = load_oracle();
        let stage = Stage::new();
        let st = &oracle["stage"];

        // Constants
        let c = &st["constants"];
        assert_close(stage.min, c["min"].as_f64().unwrap(), 1e-12, "min");
        assert_close(stage.max, c["max"].as_f64().unwrap(), 1e-12, "max");
        assert_close(stage.length, c["length"].as_f64().unwrap(), 1e-12, "length");
        assert_close(stage.stop, c["stop"].as_f64().unwrap(), 1e-12, "stop");
        assert_close(stage.half_width, c["halfWidth"].as_f64().unwrap(), 1e-12, "halfWidth");
        assert_close(stage.km, c["km"].as_f64().unwrap(), 1e-12, "km");
        assert_close(stage.junction, c["junction"].as_f64().unwrap(), 1e-12, "junction");
        assert_close(stage.hairpin, c["hairpin"].as_f64().unwrap(), 1e-12, "hairpin");
        assert_close(stage.left_hairpin, c["leftHairpin"].as_f64().unwrap(), 1e-12, "leftHairpin");
        assert_close(stage.splash, c["splash"].as_f64().unwrap(), 1e-12, "splash");
        assert_close(stage.crest, c["crest"].as_f64().unwrap(), 1e-12, "crest");

        // Pools
        let pools = st["pools"].as_array().unwrap();
        assert_eq!(stage.pools.len(), pools.len());
        for (i, p) in pools.iter().enumerate() {
            assert_close(stage.pools[i].s, p["s"].as_f64().unwrap(), 1e-12, "pool.s");
            assert_close(stage.pools[i].d, p["d"].as_f64().unwrap(), 1e-12, "pool.d");
            assert_close(stage.pools[i].rx, p["rx"].as_f64().unwrap(), 1e-12, "pool.rx");
            assert_close(stage.pools[i].rz, p["rz"].as_f64().unwrap(), 1e-12, "pool.rz");
        }

        // Pace notes
        let notes = st["notes"].as_array().unwrap();
        assert_eq!(stage.notes.len(), notes.len());
        for (i, n) in notes.iter().enumerate() {
            assert_close(stage.notes[i].s, n["s"].as_f64().unwrap(), 1e-10, "note.s");
            assert_eq!(stage.notes[i].text, n["text"].as_str().unwrap(), "note.text[{i}]");
            assert_close(stage.notes[i].speed, n["speed"].as_f64().unwrap(), 1e-5, "note.speed");
        }

        // All 108 station samples and 5 lateral offsets each
        let samples = st["samples"].as_array().unwrap();
        assert_eq!(samples.len(), 108);
        for sample in samples {
            let s = sample["s"].as_f64().unwrap();
            let pt = stage.point(s, 0.0);
            let ctx = format!("s={s}");
            assert_close(pt.x, sample["center"]["x"].as_f64().unwrap(), 1e-9, &format!("{ctx}.x"));
            assert_close(pt.y, sample["center"]["y"].as_f64().unwrap(), 1e-9, &format!("{ctx}.y"));
            assert_close(pt.z, sample["center"]["z"].as_f64().unwrap(), 1e-9, &format!("{ctx}.z"));
            assert_close(pt.yaw, sample["heading"].as_f64().unwrap(), 1e-9, &format!("{ctx}.yaw"));
            assert_close(pt.grade, sample["grade"].as_f64().unwrap(), 1e-9, &format!("{ctx}.grade"));
            assert_close(pt.curve, sample["curve"].as_f64().unwrap(), 1e-9, &format!("{ctx}.curve"));
            assert_close(stage.bank(s), sample["bank"].as_f64().unwrap(), 1e-12, &format!("{ctx}.bank"));
            assert_close(stage.edge(s, -1.0), sample["edgeLeft"].as_f64().unwrap(), 1e-10, &format!("{ctx}.edgeL"));
            assert_close(stage.edge(s, 1.0), sample["edgeRight"].as_f64().unwrap(), 1e-10, &format!("{ctx}.edgeR"));
            assert_close(stage.cut(s, -1.0), sample["cutLeft"].as_f64().unwrap(), 1e-10, &format!("{ctx}.cutL"));
            assert_close(stage.cut(s, 1.0), sample["cutRight"].as_f64().unwrap(), 1e-10, &format!("{ctx}.cutR"));
            assert_close(stage.extent(s, -1.0), sample["extentLeft"].as_f64().unwrap(), 1e-10, &format!("{ctx}.extL"));
            assert_close(stage.extent(s, 1.0), sample["extentRight"].as_f64().unwrap(), 1e-10, &format!("{ctx}.extR"));
            assert_close(stage.speed(s), sample["advisorySpeed"].as_f64().unwrap(), 1e-5, &format!("{ctx}.speed"));

            for cross in sample["cross"].as_array().unwrap() {
                let d = cross["n"].as_f64().unwrap();
                let cp = stage.point(s, d);
                let cctx = format!("s={s},d={d}");
                assert_close(cp.x, cross["x"].as_f64().unwrap(), 1e-9, &format!("{cctx}.x"));
                assert_close(cp.y, cross["height"].as_f64().unwrap(), 1e-9, &format!("{cctx}.h"));
                assert_close(cp.z, cross["z"].as_f64().unwrap(), 1e-9, &format!("{cctx}.z"));
                let surf = stage.surface(s, d, 1.0);
                let es = &cross["surface"];
                assert_close(surf.water, es["water"].as_f64().unwrap(), 1e-10, &format!("{cctx}.water"));
                assert_close(surf.gravel, es["gravel"].as_f64().unwrap(), 1e-10, &format!("{cctx}.gravel"));
                assert_close(surf.mud, es["mud"].as_f64().unwrap(), 1e-10, &format!("{cctx}.mud"));
                assert_close(surf.grip, es["grip"].as_f64().unwrap(), 1e-10, &format!("{cctx}.grip"));
                assert_close(surf.puddle, es["puddle"].as_f64().unwrap(), 1e-10, &format!("{cctx}.puddle"));
            }
        }

        // project() samples
        for p in st["projectSamples"].as_array().unwrap() {
            let (ps, pd) = stage.project(
                p["x"].as_f64().unwrap(),
                p["z"].as_f64().unwrap(),
                p["hint"].as_f64().unwrap(),
            );
            assert_close(ps, p["projectedS"].as_f64().unwrap(), 1e-9, "project.s");
            assert_close(pd, p["projectedD"].as_f64().unwrap(), 1e-9, "project.d");
        }

        // Furniture counts and first 40 props
        let furn = &st["furniture"];
        assert_eq!(stage.props.len(), furn["total"].as_u64().unwrap() as usize);
        let mut counts: BTreeMap<String, u64> = BTreeMap::new();
        for prop in &stage.props {
            let k = serde_json::to_value(prop.kind).unwrap().as_str().unwrap().to_string();
            *counts.entry(k).or_default() += 1;
        }
        let expected_counts = furn["countsByKind"].as_object().unwrap();
        for (k, v) in expected_counts {
            assert_eq!(
                counts.get(k).copied().unwrap_or(0),
                v.as_u64().unwrap(),
                "furniture count mismatch for kind={k}"
            );
        }
        for (i, ep) in furn["first40"].as_array().unwrap().iter().enumerate() {
            let ap = &stage.props[i];
            assert_eq!(ap.id, ep["id"].as_u64().unwrap() as usize, "prop[{i}].id");
            let ek = ep["kind"].as_str().unwrap();
            let ak = serde_json::to_value(ap.kind).unwrap();
            assert_eq!(ak.as_str().unwrap(), ek, "prop[{i}].kind");
            assert_close(ap.point.s, ep["s"].as_f64().unwrap(), 1e-10, &format!("prop[{i}].s"));
            assert_close(ap.point.d, ep["d"].as_f64().unwrap(), 1e-10, &format!("prop[{i}].d"));
            assert_close(ap.point.x, ep["x"].as_f64().unwrap(), 1e-9, &format!("prop[{i}].x"));
            assert_close(ap.point.y, ep["y"].as_f64().unwrap(), 1e-9, &format!("prop[{i}].y"));
            assert_close(ap.point.z, ep["z"].as_f64().unwrap(), 1e-9, &format!("prop[{i}].z"));
            assert_close(ap.radius, ep["radius"].as_f64().unwrap(), 1e-12, &format!("prop[{i}].r"));
            assert_close(ap.scale, ep["scale"].as_f64().unwrap(), 1e-12, &format!("prop[{i}].scale"));
        }
    }
}
