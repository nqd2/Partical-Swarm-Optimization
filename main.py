import argparse
from types_def.config import PSOConfig
from utils.functions import SphereFunction, RosenbrockFunction, RastriginFunction
from utils.visualizer import PSOVisualizer
from pso.optimizer import PSOOptimizer
from pso.variants import CFPSOOptimizer, BinaryPSOOptimizer, HybridPSOOptimizer

# Map command-line argument strings to Optimizer Classes
OPTIMIZER_MAP = {
    'standard': PSOOptimizer,
    'cf': CFPSOOptimizer,
    'binary': BinaryPSOOptimizer,
    'hybrid': HybridPSOOptimizer
}

FUNCTION_MAP = {
    'sphere': SphereFunction,
    'rosenbrock': RosenbrockFunction,
    'rastrigin': RastriginFunction,
    'mouse_click': SphereFunction
}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--func', type=str, default='sphere', 
        choices=['sphere', 'rosenbrock', 'rastrigin', 'mouse_click'],
        help='Choose running mode'
    )
    # Optional output parameter
    parser.add_argument(
        '--output', type=str, default=None,
        help='GIF filename to save (e.g., result.gif)'
    )
    # View parameter (Default is always True, this flag is just for clarity)
    parser.add_argument(
        '--view', action='store_true',
        help='Display window (Default is always shown)'
    )
    
    parser.add_argument(
        '--variant', type=str, default='standard',
        choices=['standard', 'cf', 'binary', 'hybrid'],
        help='Choose PSO variant'
    )
    
    args = parser.parse_args()

    # New logic: Always show window. If output is provided, record to file.
    output_path = args.output
    
    # Init
    FuncClass = FUNCTION_MAP[args.func]
    objective_func = FuncClass(dim=2)
    
    is_interactive = (args.func == 'mouse_click')
    
    config = PSOConfig(
        func_name=args.func,
        n_particles=30,
        n_iterations=5000 if is_interactive else 100,
        bounds=objective_func.default_bounds,
        w=0.7, c1=1.4, c2=1.4,
        max_velocity=0.5,
        trail_length=20,
        frames_per_step=8,
        stability_patience=0 if is_interactive else 15
    )
    # Select the optimizer class based on user input
    OptimizerClass = OPTIMIZER_MAP[args.variant]
    
    optimizer = OptimizerClass(config, objective_func)
    visualizer = PSOVisualizer(optimizer, config)
    
    # Always call show, and pass output_path for automatic recording handling
    visualizer.show(output_path=output_path)

if __name__ == "__main__":
    main()