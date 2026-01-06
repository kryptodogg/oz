// WGSL compute shader for simulating OAM generation from a UCA
// Based on the GLSL shader, adapted for WGSL syntax.

// Constants can be defined at the top or via bind groups/push constants.
const PI = 3.14159265359;

struct SimulationParams {
    radius: f32,         // Radius of the UCA
    wavelength: f32,     // Wavelength of the signal
    simulation_distance: f32, // Distance for field calculation
};

// Uniforms for simulation parameters (read-only buffer)
@group(0) @binding(0) var<uniform> sim_params: SimulationParams;

// Push constants for per-dispatch parameters
struct PushConstants {
    current_oam_order: f32, // Override OAM order for this dispatch
    simulation_radius: f32, // Radius of the simulation grid
    grid_size: u32,         // Resolution of the output grid (e.g., 256 for 256x256)
};

var<push_constant> pc: PushConstants;

// Output storage buffer for the phase map
@group(1) @binding(1) var<storage, read_write> phase_map: array<vec4<f32>>;

// Output storage buffer for the intensity map
@group(1) @binding(2) var<storage, read_write> intensity_map: array<f32>;

// Shared memory for antenna positions (pre-calculated)
// This would typically be initialized on the CPU and passed as a buffer.
// For simplicity in the shader, we'll define it directly or assume it's passed.
// A more realistic approach would be to pass antenna_positions as another buffer.

// Let's define antenna positions as a constant array for now.
// In a real scenario, this would be dynamic.
const NUM_ANTENNAS: u32 = 8;
// Pre-calculated positions for a UCA with radius 1.0 (will be scaled by sim_params.radius)
// Example positions for NUM_ANTENNAS = 8
const antenna_positions_cartesian = array<vec2<f32>, 8>(
    vec2<f32>(1.0, 0.0),     // Ant 1 (angle 0)
    vec2<f32>(0.707, 0.707), // Ant 2 (angle pi/4)
    vec2<f32>(0.0, 1.0),     // Ant 3 (angle pi/2)
    vec2<f32>(-0.707, 0.707), // Ant 4 (angle 3pi/4)
    vec2<f32>(-1.0, 0.0),    // Ant 5 (angle pi)
    vec2<f32>(-0.707, -0.707), // Ant 6 (angle 5pi/4)
    vec2<f32>(0.0, -1.0),    // Ant 7 (angle 3pi/2)
    vec2<f32>(0.707, -0.707)  // Ant 8 (angle 7pi/4)
);


// Function to calculate distance between two points in 2D
fn distance(p1: vec2<f32>, p2: vec2<f32>) -> f32 {
    return length(p1 - p2);
}

// Function to convert cartesian to polar coordinates
fn cartesian_to_polar(p: vec2<f32>) -> vec2<f32> {
    let r = length(p);
    let theta = atan2(p.y, p.x);
    return vec2<f32>(r, theta);
}

// Function to convert polar to cartesian coordinates
fn polar_to_cartesian(p: vec2<f32>) -> vec2<f32> {
    let r = p.x;
    let theta = p.y;
    return vec2<f32>(r * cos(theta), r * sin(theta));
}


@compute
@workgroup_size(16, 16, 1) // Example workgroup size
fn main(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
) {
    let N = pc.grid_size; // Grid size (dimension of the square grid)

    // Check if the invocation ID is within the grid bounds
    if (global_id.x >= N || global_id.y >= N) {
        return;
    }

    // Calculate the position of the current pixel in the simulation space
    // Map grid coordinates (0 to N-1) to simulation space coordinates (-simulation_distance to +simulation_distance)
    let pixel_coord_x = (f32(global_id.x) / f32(N - 1)) * 2.0 * pc.simulation_radius - pc.simulation_radius;
    let pixel_coord_y = (f32(global_id.y) / f32(N - 1)) * 2.0 * pc.simulation_radius - pc.simulation_radius;
    let current_pos = vec2<f32>(pixel_coord_x, pixel_coord_y);

    var total_phase = 0.0f;
    var total_intensity = 0.0f;

    // Iterate over each antenna element
    for (var i = 0u; i < NUM_ANTENNAS; i = i + 1u) {
        // Scale antenna positions by the UCA radius from simulation params
        let antenna_pos_cartesian = antenna_positions_cartesian[i] * sim_params.radius;
        
        let displacement = current_pos - antenna_pos_cartesian;
        
        // Distance from antenna to current point in simulation space
        var r_distance = distance(vec2<f32>(0.0, 0.0), displacement); // Distance from current point to antenna
        
        // Avoid division by zero or extremely small distances
        if (r_distance < 0.0001) {
            r_distance = 0.0001;
        }

        // Calculate phase shift based on distance and OAM order
        // OAM phase component: l * theta
        // theta = atan2(displacement.y, displacement.x)
        let oam_angle = atan2(displacement.y, displacement.x);
        let oam_phase_simplified = pc.current_oam_order * oam_angle;

        // Propagation phase component (for spherical wave originating from antenna)
        // Phase = k * r, where k = 2 * PI / wavelength
        // We are interested in the phase contribution from each antenna to the point.
        // The phase offset due to distance from the source antenna.
        let propagation_phase = (2.0 * PI / sim_params.wavelength) * r_distance;
        
        // Total phase at this point from this antenna contribution.
        // The total phase experienced at `current_pos` due to a wave originating from `antenna_pos`
        // includes both the propagation phase and the OAM phase component.
        // Total phase = (propagation_phase - oam_phase_simplified) if wave propagates outwards.
        // For simplicity, we'll sum the phase terms. This is a simplification.
        let current_point_phase = propagation_phase + oam_phase_simplified;
        
        total_phase = total_phase + current_point_phase;

        // Intensity: For simplicity, we can count contributing antennas or sum amplitudes.
        // Assuming unit amplitude from each antenna for simplicity.
        total_intensity = total_intensity + 1.0; // Simple count of contributing antennas
    }

    // Normalize or store results
    // Phase map: store the total phase (or a derived phase value)
    // Map the total_phase to a [0, 2*PI] range for visualization or consistent storage.
    var normalized_phase = total_phase;
    normalized_phase = normalize_angle(normalized_phase, 2.0 * PI); // Helper function to normalize phase

    let index = global_id.y * N + global_id.x; // Calculate index for 1D array
    
    // Store phase and intensity in the output buffers
    phase_map[index] = vec4<f32>(normalized_phase, 0.0, 0.0, 0.0); // Store phase in x component
    intensity_map[index] = total_intensity; // Store intensity
}

// Helper function to normalize an angle to [0, 2*PI)
fn normalize_angle(angle: f32, two_pi: f32) -> f32 {
    let normalized = fract(angle / two_pi); // Get fractional part
    return normalized * two_pi; // Scale back to [0, 2*PI)
}
