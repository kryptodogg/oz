use std::error::Error;
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SimulationParams {
    pub radius: f32,
    pub wavelength: f32,
    pub simulation_distance: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PushConstants {
    pub current_oam_order: f32,
    pub simulation_radius: f32,
    pub grid_size: u32,
}

/// Manages the WGPU compute pipeline for spatial wave shaping (Chakra Mapping).
pub struct WaveShaper {
    device: wgpu::Device,
    pipeline: wgpu::ComputePipeline,
    bind_group_0: wgpu::BindGroup,
    bind_group_1: wgpu::BindGroup,
    uniform_buffer: wgpu::Buffer,
    pub phase_map_buffer: wgpu::Buffer,
    pub intensity_map_buffer: wgpu::Buffer,
    pub grid_size: u32,
}

impl WaveShaper {
    pub async fn new(device: wgpu::Device, _queue: &wgpu::Queue) -> Result<Self, Box<dyn Error>> {
        let shader_code = wgpu::include_wgsl!("wave_shaping.wgsl");
        let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("wave_shaping_shader"),
            source: shader_code.source, // FIX: Use the source field
        });

        let simulation_params_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("wave_shaper_sim_params_layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let output_buffer_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("wave_shaper_output_buffer_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("wave_shaper_pipeline_layout"),
            bind_group_layouts: &[&simulation_params_layout, &output_buffer_layout],
            push_constant_ranges: &[wgpu::PushConstantRange {
                stages: wgpu::ShaderStages::COMPUTE,
                range: 0..std::mem::size_of::<PushConstants>() as u32,
            }],
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("wave_shaper_pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader_module,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let grid_dim: u32 = 256;
        let phase_map_buffer_size = (grid_dim * grid_dim * 16) as wgpu::BufferAddress; // vec4<f32>
        let intensity_map_buffer_size = (grid_dim * grid_dim * 4) as wgpu::BufferAddress; // f32

        let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("wave_shaper_sim_params_buffer"),
            contents: bytemuck::bytes_of(&SimulationParams {
                radius: 1.0,
                wavelength: 0.0001,
                simulation_distance: 10.0,
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let phase_map_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wave_shaper_phase_map_buffer"),
            size: phase_map_buffer_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let intensity_map_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wave_shaper_intensity_map_buffer"),
            size: intensity_map_buffer_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let bind_group_0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("wave_shaper_bind_group_0"),
            layout: &simulation_params_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        let bind_group_1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("wave_shaper_bind_group_1"),
            layout: &output_buffer_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: phase_map_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: intensity_map_buffer.as_entire_binding(),
                },
            ],
        });

        Ok(Self {
            device,
            pipeline,
            bind_group_0,
            bind_group_1,
            uniform_buffer,
            phase_map_buffer,
            intensity_map_buffer,
            grid_size: grid_dim,
        })
    }

    pub fn dispatch(
        &self,
        queue: &wgpu::Queue,
        oam_order: f32,
        simulation_radius: f32,
        simulation_distance: f32,
        wavelength_hz: f32,
    ) -> Result<(), Box<dyn Error>> {
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("wave_shaper_dispatch_encoder"),
        });

        let sim_params = SimulationParams {
            radius: 1.0,
            wavelength: wavelength_hz,
            simulation_distance,
        };
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&sim_params));

        let push_constants = PushConstants {
            current_oam_order: oam_order,
            simulation_radius,
            grid_size: self.grid_size,
        };

        {
            let mut compute_pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("wave_shaper_compute_pass"),
                timestamp_writes: None,
            });

            compute_pass.set_pipeline(&self.pipeline);
            compute_pass.set_bind_group(0, &self.bind_group_0, &[]);
            compute_pass.set_bind_group(1, &self.bind_group_1, &[]);
            compute_pass.set_push_constants(0, bytemuck::bytes_of(&push_constants)); // FIX: remove extra argument

            let workgroup_count = (self.grid_size + 15) / 16;
            compute_pass.dispatch_workgroups(workgroup_count, workgroup_count, 1);
        }

        queue.submit(Some(encoder.finish()));
        Ok(())
    }
}
