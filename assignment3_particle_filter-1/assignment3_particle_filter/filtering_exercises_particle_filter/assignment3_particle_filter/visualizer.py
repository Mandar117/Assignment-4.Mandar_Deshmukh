import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon
import time


class ParticleFilterVisualizer:
    def __init__(self, env, particle_filter):
        """Initialize visualizer with environment and filter."""
        self.env = env
        self.filter = particle_filter
        
        # Setup plot
        plt.ion()  # Enable interactive mode
        self.fig, self.ax = plt.subplots(figsize=(10, 10))
        self.fig.suptitle('Particle Filter Visualization')
        
        # Initialize visualization elements
        self.particle_scatter = None
        self.true_pos = None
        self.est_pos = None
        self.colorbar = None
        self._setup_plot()
        
        plt.tight_layout()

    def _setup_plot(self):
        """Setup the plot with environment."""
        self.ax.clear()
        self.ax.set_title('Robot Localization')
        self.ax.set_xlabel('X')
        self.ax.set_ylabel('Y')
        
        # Draw environment boundaries
        self.ax.set_xlim(0, self.env.size[0])
        self.ax.set_ylim(0, self.env.size[1])
        
        # Draw obstacles (hallway walls)
        for obstacle in self.env.obstacles:
            self.ax.add_patch(Polygon(obstacle, facecolor='gray', alpha=0.3))
        
        self.ax.grid(True)

    def update_plots(self, true_state=None):
        """Update visualization with current particle distribution."""
        # Get current particles and weights
        particles = self.filter.particles
        weights = self.filter.weights
        
        # Remove old particle scatter
        if self.particle_scatter is not None:
            self.particle_scatter.remove()
        
        # Plot particles colored by weight
        self.particle_scatter = self.ax.scatter(
            particles[:, 0], particles[:, 1],
            c=weights, 
            cmap='viridis', 
            s=50,
            alpha=0.6, 
            label='Particles',
            vmin=0,
            vmax=weights.max() if weights.max() > 0 else 1.0
        )
        
        # Get and plot estimated state
        est_state = self.filter.estimate_state()
        if self.est_pos is None:
            self.est_pos = Circle(
                (est_state[0], est_state[1]), 
                0.2, 
                color='blue',
                linewidth=2,
                fill=False,
                label='Estimated Position'
            )
            self.ax.add_patch(self.est_pos)
        else:
            self.est_pos.center = (est_state[0], est_state[1])
        
        # Update true position if provided
        if true_state is not None:
            if self.true_pos is None:
                self.true_pos = self.ax.plot(
                    true_state[0], true_state[1], 
                    'r*', 
                    markersize=20,
                    label='True State',
                    markeredgecolor='darkred',
                    markeredgewidth=1.5
                )[0]
            else:
                self.true_pos.set_data([true_state[0]], [true_state[1]])
        
        # Draw particle directions (for a subset of high-weight particles)
        n_arrows = min(20, len(particles))
        if np.sum(weights) > 0:
            # Sample particles weighted by their importance
            probs = weights / np.sum(weights)
            arrow_indices = np.random.choice(len(particles), n_arrows, p=probs, replace=False)
        else:
            arrow_indices = np.random.choice(len(particles), n_arrows, replace=False)
        
        arrow_length = 0.3
        for idx in arrow_indices:
            dx = arrow_length * np.cos(particles[idx, 2])
            dy = arrow_length * np.sin(particles[idx, 2])
            self.ax.arrow(
                particles[idx, 0], particles[idx, 1], 
                dx, dy,
                head_width=0.15, 
                head_length=0.15, 
                fc='black', 
                ec='black', 
                alpha=0.4,
                linewidth=0.5
            )
        
        # Update legend
        self.ax.legend(loc='upper right')
        
        # Update or create colorbar
        if self.colorbar is None:
            self.colorbar = plt.colorbar(self.particle_scatter, ax=self.ax, label='Particle Weights')
        else:
            self.colorbar.update_normal(self.particle_scatter)
        
        plt.pause(0.01)

    def visualize_episode(self, n_steps=100):
        """Run a visualization episode using the environment's step() method."""
        
        print("Starting Particle Filter Visualization...")
        print(f"Running for {n_steps} steps ({n_steps * 0.1:.1f} seconds)")
        print("Press Ctrl+C to stop early\n")
        
        # Reset environment
        true_pos, initial_measurement = self.env.reset()
        true_state = np.array([
            true_pos[0], 
            true_pos[1], 
            self.env.agent_heading
        ])
        
        print(f"Initial position: ({true_state[0]:.2f}, {true_state[1]:.2f}), heading: {true_state[2]:.2f}")
        
        # Reset filter
        self.filter.reset()
        
        try:
            for t in range(n_steps):
                # Generate control input - simple pattern with wall avoidance
                # Alternate between straight motion and turning
                if t % 30 < 20:
                    # Move straight most of the time
                    action = np.array([0.4, 0.0])
                elif t % 30 < 25:
                    # Turn left
                    action = np.array([0.2, 0.4])
                else:
                    # Turn right
                    action = np.array([0.2, -0.4])
                
                # Update particle filter prediction
                self.filter.predict(action)
                
                # Get sensor measurements from environment
                # The environment needs to be at the true state
                self.env.agent_pos = true_state[:2]
                self.env.agent_heading = true_state[2]
                measurements = self.env._get_sensor_reading()
                
                # Update particle filter with measurements
                self.filter.update(measurements)
                
                # Resample occasionally to focus particles
                if t % 5 == 0 and t > 0:
                    self.filter.resample()
                
                # Move the true robot state using environment dynamics
                # Use the environment's step() method
                new_state, new_measurements, collision = self.env.step(action)
                
                if collision:
                    print(f"  [t={t}] Collision detected! Robot stays at current position.")
                    # Robot stays at current position on collision
                    # Don't update true_state
                else:
                    # Update true state
                    true_state = new_state
                
                # Update visualization every step
                self.update_plots(true_state)
                
                # Add time annotation
                # Clear previous text annotations
                for txt in self.ax.texts:
                    txt.remove()
                
                self.ax.text(
                    0.02, 0.98, 
                    f'Time: {t*0.1:.1f}s',
                    transform=self.ax.transAxes, 
                    fontsize=12,
                    verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5)
                )
                
                # Calculate and display error
                est_state = self.filter.estimate_state()
                pos_error = np.linalg.norm(est_state[:2] - true_state[:2])
                heading_error = np.abs(np.arctan2(
                    np.sin(est_state[2] - true_state[2]),
                    np.cos(est_state[2] - true_state[2])
                ))
                
                self.ax.text(
                    0.02, 0.92,
                    f'Position Error: {pos_error:.3f}m\nHeading Error: {np.degrees(heading_error):.1f}°',
                    transform=self.ax.transAxes,
                    fontsize=10,
                    verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5)
                )
                
                # Print progress
                if t % 10 == 0:
                    print(f"  Step {t:3d}: Pos=({true_state[0]:.2f}, {true_state[1]:.2f}), "
                          f"Error={pos_error:.3f}m, "
                          f"Particles={len(self.filter.particles)}")
                
                # Small delay for visualization
                time.sleep(0.1)
                
        except KeyboardInterrupt:
            print("\n\nVisualization interrupted by user")
        except Exception as e:
            print(f"\n\nError during visualization: {e}")
            import traceback
            traceback.print_exc()
        
        print(f"\nVisualization complete!")
        print(f"Final position error: {pos_error:.3f}m")
        print(f"Final heading error: {np.degrees(heading_error):.1f}°")
        
        plt.ioff()
        plt.show()


# For backwards compatibility
FilterVisualizer = ParticleFilterVisualizer