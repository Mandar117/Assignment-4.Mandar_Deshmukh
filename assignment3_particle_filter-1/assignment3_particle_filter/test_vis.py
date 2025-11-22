"""
Corrected Test Visualization Script for Particle Filter
Uses the proper environment API and handles collisions correctly
"""

import sys
import os

# Add the parent directory to path if needed
# Adjust this path based on your directory structure
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import from the actual package structure
try:
    from filtering_exercises_particle_filter.environments.multimodal_world import MultiModalWorld
    from filtering_exercises_particle_filter.assignment3_particle_filter.particle_filter import ParticleFilter
    print("✓ Loaded from installed package")
except ImportError:
    print("⚠ Could not import from installed package")
    print("  Make sure you ran: pip install -e . from assignment3_particle_filter directory")
    sys.exit(1)

# Import the corrected visualizer
try:
    # Try to import from the package first
    from filtering_exercises_particle_filter.utils.visualizer import ParticleFilterVisualizer
    print("✓ Using package visualizer")
except ImportError:
    # Fall back to local corrected version
    print("⚠ Using local corrected visualizer")
    # You'll need to replace the visualizer.py in your package with the corrected version

def main():
    """Run particle filter visualization with corrected behavior."""
    
    print("\n" + "="*60)
    print("PARTICLE FILTER VISUALIZATION")
    print("="*60 + "\n")
    
    # Create environment
    print("Creating MultiModalWorld environment...")
    env = MultiModalWorld()
    print(f"  Environment size: {env.size}")
    print(f"  Number of beams: {env.n_beams}")
    print(f"  Sensor noise std: {env.sensor_noise_std}")
    
    # Create particle filter
    print("\nCreating Particle Filter...")
    num_particles = 100
    pf = ParticleFilter(env, num_particles=num_particles)
    print(f"  Number of particles: {num_particles}")
    print(f"  Motion noise (alpha1): {pf.alpha1}")
    print(f"  Motion noise (alpha2): {pf.alpha2}")
    print(f"  Resampling noise: {pf.resampling_noise}")
    
    # Create visualizer
    print("\nCreating Visualizer...")
    vis = ParticleFilterVisualizer(env, pf)
    
    # Run visualization
    print("\nStarting visualization...")
    print("  The robot will move in the hallway environment")
    print("  Watch the particles converge to the true position")
    print("  Press Ctrl+C to stop early")
    print("\n" + "="*60 + "\n")
    
    try:
        vis.visualize_episode(n_steps=100)
    except Exception as e:
        print(f"\nError during visualization: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "="*60)
    print("Visualization complete!")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()