//! cargo run --release --example gemm_bench -- [--device integrated]
//! Wall-clock medians include submission and completion, amortized across dispatches.
use anyhow::{ensure, Result};
use index_tts_wgpu::{
    gpu::{
        bindings::make_bind_group,
        device::{open_device, DeviceState},
        readback::{download_f32, ReadbackLabel},
        shaders::validate_shader,
    },
    nn::{f16_to_f32, f32_to_f16},
};
use std::time::Instant;
use wgpu::{util::DeviceExt, BufferUsages as Usage};

macro_rules! shader {
    ($name:literal) => {
        include_str!(concat!("../src/shaders/nn/", $name, ".wgsl"))
    };
}

struct Kernel {
    name: &'static str,
    tile: (u32, u32),
    bytes: u32,
    pipeline: wgpu::ComputePipeline,
}

fn kernels(dev: &DeviceState, conv: bool, residual: bool) -> Result<Vec<Kernel>> {
    let mut specs = vec![("gemm16", shader!("gemm16"), (64, 64))];
    if conv {
        specs.push(("reflect", shader!("conv1d_k5_reflect"), (64, 64)));
    } else {
        specs.extend([
            ("64x64", shader!("gemm16_dense_64x64"), (64, 64)),
            ("64x128", shader!("gemm16_dense_64x128"), (64, 128)),
            ("128x64", shader!("gemm16_dense_128x64"), (128, 64)),
        ]);
        if dev.shader_f16 && dev.device.features().contains(wgpu::Features::SHADER_F16) {
            specs.push(("half64x128", shader!("gemm16_dense_f16_64x128"), (64, 128)));
        }
    }
    specs
        .into_iter()
        .map(|(name, src, tile)| {
            let bytes = validate_shader(name, src)?;
            ensure!(name != "reflect" || bytes <= 8704);
            let mut constants = vec![("add_residual", residual as u8 as f64)];
            if name == "gemm16" {
                constants.push(("CONVOLUTION", conv as u8 as f64));
            }
            let module = dev
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(name),
                    source: wgpu::ShaderSource::Wgsl(src.into()),
                });
            let pipeline = dev
                .device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(name),
                    layout: None,
                    module: &module,
                    entry_point: Some("main"),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants: &constants,
                        ..Default::default()
                    },
                    cache: None,
                });
            Ok(Kernel {
                name,
                tile,
                bytes,
                pipeline,
            })
        })
        .collect()
}

#[derive(Clone, Copy, Debug)]
struct Shape {
    batch: u32,
    m: u32,
    k: u32,
    n: u32,
    taps: u32,
}

struct Inputs {
    x: Vec<f32>,
    w: Vec<u16>,
    bias: Vec<f32>,
    initial: Vec<f32>,
}

fn reflected(i: i32, m: u32) -> u32 {
    let last = m as i32 - 1;
    let r = if i < 0 {
        -i
    } else if i > last {
        2 * last - i
    } else {
        i
    };
    r.clamp(0, last) as u32
}

impl Inputs {
    fn new(s: Shape) -> Self {
        let mut state = 123456789u32;
        let mut sample = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 8) as f32 / 8388608.0 - 1.0
        };
        Self {
            x: (0..s.batch * s.m * s.k).map(|_| sample()).collect(),
            w: (0..s.taps * s.k * s.n)
                .map(|_| f32_to_f16(sample() * 0.05))
                .collect(),
            bias: (0..s.n).map(|_| sample()).collect(),
            initial: (0..s.batch * s.m * s.n).map(|_| sample()).collect(),
        }
    }

    // Independent scalar reference, including a nonzero residual for both batches.
    fn reference(&self, s: Shape, residual: bool) -> Vec<f32> {
        (0..s.batch * s.m * s.n)
            .map(|idx| {
                let row = idx / s.n;
                let col = idx % s.n;
                let mut sum = 0.0f64;
                for tap in 0..s.taps {
                    let t = (row % s.m + tap) as i32 - (s.taps / 2) as i32;
                    let r = row / s.m * s.m + reflected(t, s.m);
                    for c in 0..s.k {
                        let w = f16_to_f32(self.w[((tap * s.k + c) * s.n + col) as usize]);
                        sum += self.x[(r * s.k + c) as usize] as f64 * w as f64;
                    }
                }
                sum as f32
                    + self.bias[col as usize]
                    + if residual {
                        self.initial[idx as usize]
                    } else {
                        0.0
                    }
            })
            .collect()
    }
}

struct Job<'a> {
    kernel: &'a Kernel,
    group: wgpu::BindGroup,
    y: wgpu::Buffer,
    grid: (u32, u32, u32),
    rows: u32,
}

impl<'a> Job<'a> {
    fn new(dev: &DeviceState, kernel: &'a Kernel, s: Shape, input: &Inputs) -> Self {
        // Current convolution runs on [batch,m+4,k] with pad_override=0.
        // The first m outputs per batch are valid. Stage outside the timing loop.
        let staged = s.taps == 5 && kernel.name == "gemm16";
        let rows = if staged { s.m + 4 } else { s.m };
        let mut padded = Vec::new();
        let mut initial = Vec::new();
        if staged {
            for batch in 0..s.batch {
                for i in 0..rows {
                    let start = ((batch * s.m + reflected(i as i32 - 2, s.m)) * s.k) as usize;
                    padded.extend_from_slice(&input.x[start..start + s.k as usize]);
                }
                let len = (s.m * s.n) as usize;
                let start = batch as usize * len;
                initial.extend_from_slice(&input.initial[start..start + len]);
                initial.resize(initial.len() + 4 * s.n as usize, 0.);
            }
        }
        let buffer = |contents: &[u8], usage| {
            dev.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(kernel.name),
                    contents,
                    usage,
                })
        };
        let params = [
            rows,
            s.n,
            s.k,
            s.taps,
            1,
            if staged { 0 } else { s.taps / 2 },
        ];
        let p = buffer(bytemuck::cast_slice(&params), Usage::UNIFORM);
        let x = buffer(
            bytemuck::cast_slice(if staged { &padded } else { &input.x }),
            Usage::STORAGE,
        );
        let w = buffer(bytemuck::cast_slice(&input.w), Usage::STORAGE);
        let b = buffer(bytemuck::cast_slice(&input.bias), Usage::STORAGE);
        let y = buffer(
            bytemuck::cast_slice(if staged { &initial } else { &input.initial }),
            Usage::STORAGE | Usage::COPY_SRC,
        );
        let group = make_bind_group(
            &dev.device,
            &kernel.pipeline.get_bind_group_layout(0),
            kernel.name,
            &[&p, &x, &w, &b, &y],
        );
        let grid = (
            s.n.div_ceil(kernel.tile.1),
            rows.div_ceil(kernel.tile.0),
            s.batch,
        );
        Self {
            kernel,
            group,
            y,
            grid,
            rows,
        }
    }

    fn run(&self, dev: &DeviceState, count: u32) -> Result<f64> {
        let mut encoder = dev.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.kernel.pipeline);
            pass.set_bind_group(0, &self.group, &[]);
            for _ in 0..count {
                pass.dispatch_workgroups(self.grid.0, self.grid.1, self.grid.2);
            }
        }
        let commands = encoder.finish();
        let start = Instant::now();
        dev.queue.submit(Some(commands));
        dev.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| anyhow::anyhow!("{e:?}"))?;
        Ok(start.elapsed().as_secs_f64() * 1e3 / count as f64)
    }

    fn output(&self, dev: &DeviceState, s: Shape) -> Result<Vec<f32>> {
        self.run(dev, 1)?;
        let data = download_f32(
            &dev.device,
            &dev.queue,
            &self.y,
            0,
            (s.batch * self.rows * s.n) as usize,
            ReadbackLabel {
                resource: self.kernel.name,
                error_prefix: "bench ",
                callback_with_source: true,
            },
        )?;
        Ok(data
            .chunks_exact((self.rows * s.n) as usize)
            .flat_map(|batch| &batch[..(s.m * s.n) as usize])
            .copied()
            .collect())
    }
}

fn errors(got: &[f32], expected: &[f32]) -> Result<(f64, f64)> {
    ensure!(got.len() == expected.len());
    let (mut max, mut diff, mut norm) = (0.0f64, 0.0, 0.0);
    for (&v, &r) in got.iter().zip(expected) {
        ensure!(v.is_finite() && r.is_finite(), "nonfinite result");
        let d = v as f64 - r as f64;
        max = max.max(d.abs());
        diff += d * d;
        norm += (r as f64).powi(2);
    }
    Ok((max, (diff / norm.max(1e-30)).sqrt()))
}

fn check(dev: &DeviceState, list: &[Kernel], taps: u32, residual: bool) -> Result<()> {
    let mut worst = vec![(0f64, 0f64); list.len()];
    for m in [1, 2, 3, 4, 63, 64, 65, 474] {
        let s = Shape {
            batch: 2,
            m,
            k: 20,
            n: 132,
            taps,
        };
        let input = Inputs::new(s);
        let expected = input.reference(s, residual);
        for (kernel, pair) in list.iter().zip(&mut worst) {
            let out = Job::new(dev, kernel, s, &input).output(dev, s)?;
            let (a, l) = errors(&out, &expected)?;
            ensure!(
                a < 1e-4 && l < 1e-4,
                "{} {s:?} residual={residual} max={a} rel={l}",
                kernel.name
            );
            pair.0 = pair.0.max(a);
            pair.1 = pair.1.max(l);
        }
    }
    for (kernel, (a, l)) in list.iter().zip(worst) {
        println!(
            "CPU taps={taps} residual={residual} {} max_abs={a:.3e} rel_l2={l:.3e}",
            kernel.name
        );
    }
    Ok(())
}

fn bench(dev: &DeviceState, list: &[Kernel], s: Shape) -> Result<()> {
    let input = Inputs::new(s);
    let jobs: Vec<_> = list.iter().map(|k| Job::new(dev, k, s, &input)).collect();
    let reference = jobs[0].output(dev, s)?;
    let mut checks = vec![(0., 0.)];
    for job in &jobs[1..] {
        let (a, l) = errors(&job.output(dev, s)?, &reference)?;
        ensure!(
            a < 1e-4 && l < 1e-4,
            "{} {s:?} max={a} rel={l}",
            job.kernel.name
        );
        checks.push((a, l));
    }
    let count = if s.taps == 5 { 4 } else { 16 };
    for job in &jobs {
        job.run(dev, count)?;
    }
    let mut samples = vec![Vec::new(); jobs.len()];
    for round in 0..11 {
        for j in 0..jobs.len() {
            let i = (j + round) % jobs.len();
            samples[i].push(jobs[i].run(dev, count)?);
        }
    }
    let ops = 2. * s.batch as f64 * s.m as f64 * s.n as f64 * s.k as f64 * s.taps as f64;
    println!("{s:?} kernel bytes median_ms GFLOP/s max_abs rel_l2");
    let mut best = (f64::INFINITY, "");
    for ((k, times), (a, l)) in list.iter().zip(&mut samples).zip(checks) {
        times.sort_by(f64::total_cmp);
        let ms = times[times.len() / 2];
        if ms < best.0 {
            best = (ms, k.name);
        }
        println!(
            "{:12} {:5} {ms:.5} {:.1} {a:.3e} {l:.3e}",
            k.name,
            k.bytes,
            ops / ms / 1e6
        );
    }
    println!("winner {}", best.1);
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let selector = match (args.next().as_deref(), args.next(), args.next()) {
        (None, None, None) => None,
        (Some("--device"), Some(s), None) => Some(s),
        _ => anyhow::bail!("usage: gemm_bench [--device <selector>]"),
    };
    let dev = open_device(selector.as_deref())?;
    println!("{}", dev.report.summary());
    println!(
        "shader_f16 enabled={}",
        dev.device.features().contains(wgpu::Features::SHADER_F16)
    );
    for taps in [1, 5] {
        let list = kernels(&dev, taps == 5, false)?;
        check(&dev, &list, taps, false)?;
        check(&dev, &kernels(&dev, taps == 5, true)?, taps, true)?;
        if taps == 1 {
            for (m, k, n) in [
                (948, 512, 1536),
                (948, 1536, 512),
                (948, 512, 512),
                (1600, 512, 1536),
                (1600, 1536, 512),
            ] {
                bench(
                    &dev,
                    &list,
                    Shape {
                        batch: 1,
                        m,
                        k,
                        n,
                        taps,
                    },
                )?;
            }
        } else {
            for m in [474, 800] {
                bench(
                    &dev,
                    &list,
                    Shape {
                        batch: 2,
                        m,
                        k: 512,
                        n: 1024,
                        taps,
                    },
                )?;
            }
        }
    }
    Ok(())
}
