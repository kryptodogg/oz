use bevy::prelude::*;
use crate::shaders::wave_shaping::WaveShaper;
use tokio::sync::broadcast;

#[derive(Resource)]
pub struct WgpuContext {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
}

#[derive(Resource)]
pub struct WaveShaperResource {
    pub wave_shaper: WaveShaper,
    pub grid_size: u32,
}

#[derive(Resource, Default, Clone, Copy)]
pub struct InputFrequency {
    pub frequency_hz: f32,
}

#[derive(Resource)]
pub struct FrequencyUpdateReceiver(pub broadcast::Receiver<f32>);
