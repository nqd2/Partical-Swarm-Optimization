import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy.interpolate import CubicSpline
from collections import deque
from PIL import Image # <--- NEW: Need this library for image processing
from pso.optimizer import PSOOptimizer
from types_def.config import PSOConfig

class PSOVisualizer:
    def __init__(self, optimizer: PSOOptimizer, config: PSOConfig):
        self.optimizer = optimizer
        self.config = config
        
        self.fig, self.ax = plt.subplots(figsize=(8, 6))
        
        if self.config.func_name == 'mouse_click':
            self.fig.canvas.mpl_connect('button_press_event', self.on_click)
            self.interactive_mode = True
        else:
            self.interactive_mode = False
        
        self.contour_plot = None 
        self.setup_background()
        
        smooth_trail_capacity = config.trail_length * config.frames_per_step
        self.smooth_trails_data = [deque(maxlen=smooth_trail_capacity) for _ in range(config.n_particles)]

        self.trails = []
        for _ in range(config.n_particles):
            line, = self.ax.plot([], [], color='white', alpha=0.4, linewidth=1)
            self.trails.append(line)

        self.scat_particles = self.ax.scatter([], [], c='red', s=40, zorder=10)
        self.scat_gbest = self.ax.scatter([], [], c='yellow', marker='*', s=200, edgecolors='black', zorder=11)
        
        true_pos = self.optimizer.objective_func.known_best_pos
        marker_style = 'X' if self.interactive_mode else '+'
        self.scat_target = self.ax.scatter(true_pos[0], true_pos[1], c='#00FF00', marker=marker_style, s=150, edgecolors='black', zorder=9)

        self.current_pos = np.array([p.position for p in self.optimizer.swarm])
        self.prev_pos = self.current_pos.copy() 
        for i in range(config.n_particles):
            self.smooth_trails_data[i].append(self.current_pos[i])

        self.scat_particles.set_offsets(self.current_pos)
        self.is_running = False
        self.stable_counter = 0
        self.pso_iter_count = 0
        self.animation_queue = []
        
        title_mode = "INTERACTIVE (Click allowed)" if self.interactive_mode else "VIEW ONLY"
        self.ax.set_title(f"Func: {config.func_name} | Mode: {title_mode}")
        
        # --- NEW: Variables for Live Recording ---
        self.save_path = None
        self.recorded_frames = [] # Buffer to store images
        # Register window close event to save file
        self.fig.canvas.mpl_connect('close_event', self.on_close)

    def setup_background(self):
        if self.contour_plot:
            try:
                self.contour_plot.remove()
            except (AttributeError, ValueError, TypeError):
                if hasattr(self.contour_plot, 'collections'):
                    for c in self.contour_plot.collections: c.remove()
        
        low, high = self.config.bounds
        x = np.linspace(low, high, 100)
        y = np.linspace(low, high, 100)
        X, Y = np.meshgrid(x, y)
        Z = np.zeros_like(X)
        for i in range(X.shape[0]):
            for j in range(X.shape[1]):
                Z[i, j] = self.optimizer.objective_func(np.array([X[i, j], Y[i, j]]))
        
        self.contour_plot = self.ax.contourf(X, Y, Z, levels=40, cmap='viridis', alpha=0.6)
        self.ax.set_xlim(low, high)
        self.ax.set_ylim(low, high)

    def on_click(self, event):
        if not self.interactive_mode: return
        if event.inaxes != self.ax: return
        x, y = event.xdata, event.ydata
        self.optimizer.set_mouse_target(x, y)
        self.scat_target.set_offsets(np.array([[x, y]]))
        self.setup_background() 
        if not self.is_running:
            self.is_running = True
            self.stable_counter = self.config.stability_patience

    # --- NEW: Function to handle window close event ---
    def on_close(self, event):
        if self.save_path and self.recorded_frames:
            print(f"\nSaving {len(self.recorded_frames)} frames to GIF file: {self.save_path}...")
            # Save image list as GIF
            self.recorded_frames[0].save(
                self.save_path,
                save_all=True,
                append_images=self.recorded_frames[1:],
                duration=30, # Duration per frame (ms) ~ 33fps
                loop=0
            )
            print(">>> SAVED SUCCESSFULLY!")

    def generate_spline_frames(self, start_pos, end_pos, prev_pos_ref):
        # (Keep old code as is)
        n_particles = start_pos.shape[0]
        steps = self.config.frames_per_step
        frames = []
        t_points = [-1, 0, 1]
        t_interp = np.linspace(0, 1, steps + 1)[1:] 
        for i in range(n_particles):
            points = np.vstack([prev_pos_ref[i], start_pos[i], end_pos[i]])
            cs = CubicSpline(t_points, points, axis=0, bc_type='natural')
            interpolated = cs(t_interp)
            frames.append(interpolated)
        frames_np = np.array(frames)
        swarm_frames = []
        for s in range(steps):
            swarm_frames.append(frames_np[:, s, :])
        return swarm_frames

    def capture_frame(self):
        """Capture screenshot of current graph"""
        try:
            # Lấy buffer RGBA từ Matplotlib backend
            self.fig.canvas.draw_idle()
            # Tùy phiên bản Matplotlib mà hàm lấy buffer khác nhau
            if hasattr(self.fig.canvas, 'buffer_rgba'):
                buf = self.fig.canvas.buffer_rgba()
            else:
                buf = self.fig.canvas.tostring_rgb()
            
            # Convert to Numpy array and then to PIL Image
            l, b, w, h = self.fig.bbox.bounds
            w, h = int(w), int(h)
            
            # Process buffer
            if isinstance(buf, memoryview):
                buf = np.array(buf)
            else:
                buf = np.frombuffer(buf, dtype=np.uint8)

            # Reshape (Canvas RGBA has 4 color channels)
            if buf.shape[0] == w * h * 4:
                img = Image.frombuffer('RGBA', (w, h), buf)
                img = img.convert('RGB') # Convert to RGB for lighter GIF file
            else:
                # Fallback for RGB
                img = Image.frombuffer('RGB', (w, h), buf)

            self.recorded_frames.append(img)
        except Exception as e:
            # Skip capture errors if backend is not ready
            pass

    def update(self, frame):
        # 1. Update logic (as before)
        if not self.is_running:
            changed = self.optimizer.explore_background()
            new_gb_pos, new_gb_val = self.optimizer.get_global_best()
            self.scat_gbest.set_offsets(new_gb_pos)
            if changed: self.stable_counter = 0
            else: self.stable_counter += 1
            if self.stable_counter >= self.config.stability_patience:
                self.is_running = True
            artists = [self.scat_particles, self.scat_gbest, self.scat_target]
        else:
            if not self.animation_queue:
                if self.interactive_mode:
                    if self.pso_iter_count >= self.config.n_iterations: pass 
                else:
                    if self.pso_iter_count >= self.config.n_iterations:
                         return [self.scat_particles, self.scat_gbest] + self.trails

                next_pos = self.optimizer.run_one_iteration()
                self.pso_iter_count += 1
                smooth_frames = self.generate_spline_frames(self.current_pos, next_pos, self.prev_pos)
                self.prev_pos = self.current_pos.copy()
                self.current_pos = next_pos.copy()
                self.animation_queue.extend(smooth_frames)

            if self.animation_queue:
                draw_pos = self.animation_queue.pop(0)
                self.scat_particles.set_offsets(draw_pos)
                gb_pos, gb_val = self.optimizer.get_global_best()
                self.scat_gbest.set_offsets(gb_pos)
                for i in range(self.config.n_particles):
                    self.smooth_trails_data[i].append(draw_pos[i])
                    data = np.array(self.smooth_trails_data[i])
                    if len(data) > 1: self.trails[i].set_data(data[:, 0], data[:, 1])
            
            artists = [self.scat_particles, self.scat_gbest, self.scat_target] + self.trails

        # 2. --- NEW: RECORD IF REQUESTED ---
        if self.save_path:
            self.capture_frame()

        return artists

    def show(self, output_path=None):
        """
        :param output_path: If provided, enables 'Live Recording' mode.
        """
        self.save_path = output_path
        if self.save_path:
            print(f">>> LIVE RECORDING: Recording to RAM. Will save '{self.save_path}' when you close the window.")
        
        # Run infinite animation (if interactive) or by iterations
        frames = None if self.interactive_mode else (self.config.n_iterations * self.config.frames_per_step + 200)
        
        anim = FuncAnimation(
            self.fig, 
            self.update, 
            frames=frames, 
            interval=20, 
            blit=False, # Blit must be False to capture screenshots
            repeat=False, 
            cache_frame_data=False
        )
        plt.show()