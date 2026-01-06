struct Particle {
    position: vec2<f32>,
    velocity: vec2<f32>,
    color: vec4<f32>,
    life: f32,
};

struct SimParams {
    delta_time: f32,
    vlf_intensity: f32,
    rf_intensity: f32,
    vhf_intensity: f32,
};

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read_write> particles: array<Particle>;

// Standard wavelength to RGB function (NM)
fn wavelength_to_rgb(wavelength: f32) -> vec3<f32> {
    var r = 0.0;
    var g = 0.0;
    var b = 0.0;

    if (wavelength >= 380.0 && wavelength < 440.0) {
        r = -(wavelength - 440.0) / (440.0 - 380.0);
        g = 0.0;
        b = 1.0;
    } else if (wavelength >= 440.0 && wavelength < 490.0) {
        r = 0.0;
        g = (wavelength - 440.0) / (490.0 - 440.0);
        b = 1.0;
    } else if (wavelength >= 490.0 && wavelength < 510.0) {
        r = 0.0;
        g = 1.0;
        b = -(wavelength - 510.0) / (510.0 - 490.0);
    } else if (wavelength >= 510.0 && wavelength < 580.0) {
        r = (wavelength - 510.0) / (580.0 - 510.0);
        g = 1.0;
        b = 0.0;
    } else if (wavelength >= 580.0 && wavelength < 645.0) {
        r = 1.0;
        g = -(wavelength - 645.0) / (645.0 - 580.0);
        b = 0.0;
    } else if (wavelength >= 645.0 && wavelength <= 780.0) {
        r = 1.0;
        g = 0.0;
        b = 0.0;
    }

    // Intensity falloff at the ends of the spectrum
    var factor = 0.0;
    if (wavelength >= 380.0 && wavelength < 420.0) {
        factor = 0.3 + 0.7 * (wavelength - 380.0) / (420.0 - 380.0);
    } else if (wavelength >= 420.0 && wavelength < 701.0) {
        factor = 1.0;
    } else if (wavelength >= 701.0 && wavelength <= 780.0) {
        factor = 0.3 + 0.7 * (780.0 - wavelength) / (780.0 - 701.0);
    }

    return vec3<f32>(r * factor, g * factor, b * factor);
}

// "Chakra" Resonant Color Logic
// sound_freq in Hz
fn chakra_color(sound_freq: f32) -> vec3<f32> {
    let light_freq_red_lower = 400000000000000.0; // 400 THz
    let speed_of_light = 299792458.0;

    var f = sound_freq;
    if (f <= 0.0) { return vec3<f32>(0.0); }

    // Shift to visible spectrum (400-800 THz)
    // Direct calculation instead of while loop for GPU efficiency
    let octaves = ceil(log2(light_freq_red_lower / f));
    let light_freq = f * pow(2.0, octaves);
    
    let wavelength_nm = (speed_of_light / light_freq) * 1000000000.0;
    return wavelength_to_rgb(wavelength_nm);
}

@compute @workgroup_size(64)
fn update(@builtin(global_invocation_id) id: vec3<u32>) {
    let idx = id.x;
    var p = particles[idx];

    p.position += p.velocity * params.delta_time;
    p.life -= params.delta_time;

    if (p.life <= 0.0) {
        p.position = vec2<f32>(0.0, 0.0);
        p.life = 1.0 + (f32(idx) % 100.0) / 100.0; // Var life
        
        // Map intensities to distinct Chakra frequencies
        // VLF: ~100Hz -> Red
        // RF: ~1MHz -> Greenish
        // VHF: ~100MHz -> Violet
        let vlf_color = chakra_color(100.0) * params.vlf_intensity;
        let rf_color = chakra_color(1000000.0) * params.rf_intensity;
        let vhf_color = chakra_color(100000000.0) * params.vhf_intensity;
        
        p.color = vec4<f32>(vlf_color + rf_color + vhf_color, 1.0);
    }

    particles[idx] = p;
}

struct VertexOutput {
    @builtin(position) pos: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn vs_main(@builtin(instance_index) idx: u32, @builtin(vertex_index) v_idx: u32) -> VertexOutput {
    let p = particles[idx];
    let pos = p.position;
    let scale = p.life * 0.02;
    
    var v_pos = vec2<f32>(0.0, 0.0);
    if (v_idx == 0u) { v_pos = vec2<f32>(-1.0, -1.0); }
    else if (v_idx == 1u) { v_pos = vec2<f32>(1.0, -1.0); }
    else if (v_idx == 2u) { v_pos = vec2<f32>(-1.0, 1.0); }
    else { v_pos = vec2<f32>(1.0, 1.0); }

    var out: VertexOutput;
    out.pos = vec4<f32>(pos + v_pos * scale, 0.0, 1.0);
    out.color = p.color;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    return in.color;
}