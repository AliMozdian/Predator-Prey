# predator_prey_rl/gui/experiment_gui.py
"""
Interactive GUI for running experiments and viewing results.
Simple Tkinter interface for easy experimentation.
"""

import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from tkinter.scrolledtext import ScrolledText
import threading
import os
import sys
from PIL import Image, ImageTk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# Import experiment modules
from utils.constants import EnvConfig
from agents.q_agent import QConfig
from experiments.train_with_metrics import run_complete_experiment
from experiments.analyze_results import load_scenario_results, compare_scenarios, analyze_learning_curves
from visualization.enhanced_plots import plot_comparison_with_params, get_scenario_params


class ExperimentGUI:
    """Interactive GUI for predator-prey RL experiments."""
    
    def __init__(self, root):
        self.root = root
        self.root.title("Predator-Prey RL Experiment GUI")
        self.root.geometry("1200x800")
        
        # Experiment running state
        self.running = False
        
        # Create UI
        self.create_widgets()
        
    def create_widgets(self):
        """Create all GUI widgets."""
        # Create notebook (tabs)
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill='both', expand=True, padx=5, pady=5)
        
        # Tab 1: Run Experiment
        self.tab_experiment = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_experiment, text="Run Experiment")
        self.create_experiment_tab()
        
        # Tab 2: View Results
        self.tab_results = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_results, text="View Results")
        self.create_results_tab()
        
        # Tab 3: Compare Scenarios
        self.tab_compare = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_compare, text="Compare Scenarios")
        self.create_compare_tab()
        
    def create_experiment_tab(self):
        """Create the experiment configuration and run tab."""
        # Left panel: Configuration
        left_frame = ttk.LabelFrame(self.tab_experiment, text="Experiment Configuration", padding=10)
        left_frame.grid(row=0, column=0, sticky='nsew', padx=5, pady=5)
        
        row = 0
        
        # Grid Size
        ttk.Label(left_frame, text="Grid Size:").grid(row=row, column=0, sticky='w', pady=2)
        self.grid_size_var = tk.IntVar(value=8)
        ttk.Spinbox(left_frame, from_=4, to=12, textvariable=self.grid_size_var, width=10).grid(row=row, column=1, pady=2)
        row += 1
        
        # Number of Hunters
        ttk.Label(left_frame, text="Number of Hunters:").grid(row=row, column=0, sticky='w', pady=2)
        self.hunters_var = tk.IntVar(value=2)
        ttk.Spinbox(left_frame, from_=1, to=5, textvariable=self.hunters_var, width=10).grid(row=row, column=1, pady=2)
        row += 1
        
        # Max Steps
        ttk.Label(left_frame, text="Max Steps per Episode:").grid(row=row, column=0, sticky='w', pady=2)
        self.max_steps_var = tk.IntVar(value=80)
        ttk.Spinbox(left_frame, from_=20, to=200, increment=10, textvariable=self.max_steps_var, width=10).grid(row=row, column=1, pady=2)
        row += 1
        
        # Prey Policy
        ttk.Label(left_frame, text="Prey Policy:").grid(row=row, column=0, sticky='w', pady=2)
        self.prey_policy_var = tk.StringVar(value="random")
        prey_combo = ttk.Combobox(left_frame, textvariable=self.prey_policy_var, 
                                  values=["random", "flee"], state='readonly', width=10)
        prey_combo.grid(row=row, column=1, pady=2)
        row += 1
        
        # Reward Mode
        ttk.Label(left_frame, text="Reward Mode:").grid(row=row, column=0, sticky='w', pady=2)
        self.reward_mode_var = tk.StringVar(value="cooperative")
        reward_combo = ttk.Combobox(left_frame, textvariable=self.reward_mode_var,
                                    values=["cooperative", "selfish"], state='readonly', width=10)
        reward_combo.grid(row=row, column=1, pady=2)
        row += 1
        
        # Boundary Type
        ttk.Label(left_frame, text="Boundary:").grid(row=row, column=0, sticky='w', pady=2)
        self.torus_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(left_frame, text="Torus (wraparound)", variable=self.torus_var).grid(row=row, column=1, sticky='w', pady=2)
        row += 1
        
        # State Mode
        ttk.Label(left_frame, text="State Representation:").grid(row=row, column=0, sticky='w', pady=2)
        self.state_mode_var = tk.StringVar(value="simple")
        state_combo = ttk.Combobox(left_frame, textvariable=self.state_mode_var,
                                   values=["simple", "enhanced"], state='readonly', width=10)
        state_combo.grid(row=row, column=1, pady=2)
        row += 1
        
        # Separator
        ttk.Separator(left_frame, orient='horizontal').grid(row=row, column=0, columnspan=2, sticky='ew', pady=10)
        row += 1
        
        # Training Episodes
        ttk.Label(left_frame, text="Training Episodes:").grid(row=row, column=0, sticky='w', pady=2)
        self.train_episodes_var = tk.IntVar(value=3000)
        ttk.Spinbox(left_frame, from_=500, to=10000, increment=500, textvariable=self.train_episodes_var, width=10).grid(row=row, column=1, pady=2)
        row += 1
        
        # Evaluation Episodes
        ttk.Label(left_frame, text="Eval Episodes:").grid(row=row, column=0, sticky='w', pady=2)
        self.eval_episodes_var = tk.IntVar(value=300)
        ttk.Spinbox(left_frame, from_=100, to=1000, increment=100, textvariable=self.eval_episodes_var, width=10).grid(row=row, column=1, pady=2)
        row += 1
        
        # Run button
        self.run_button = ttk.Button(left_frame, text="▶ Run Experiment", command=self.run_experiment, style='Accent.TButton')
        self.run_button.grid(row=row, column=0, columnspan=2, pady=20, sticky='ew')
        row += 1
        
        # Right panel: Output
        right_frame = ttk.LabelFrame(self.tab_experiment, text="Experiment Output", padding=10)
        right_frame.grid(row=0, column=1, sticky='nsew', padx=5, pady=5)
        
        self.output_text = ScrolledText(right_frame, width=70, height=35, wrap=tk.WORD)
        self.output_text.pack(fill='both', expand=True)
        
        # Configure grid weights
        self.tab_experiment.grid_columnconfigure(1, weight=1)
        self.tab_experiment.grid_rowconfigure(0, weight=1)
        
    def create_results_tab(self):
        """Create the results viewing tab."""
        # Top: Scenario selector
        top_frame = ttk.Frame(self.tab_results)
        top_frame.pack(fill='x', padx=5, pady=5)
        
        ttk.Label(top_frame, text="Select Scenario:").pack(side='left', padx=5)
        self.scenario_var = tk.StringVar()
        self.scenario_combo = ttk.Combobox(top_frame, textvariable=self.scenario_var, width=50, state='readonly')
        self.scenario_combo.pack(side='left', padx=5, fill='x', expand=True)
        self.scenario_combo.bind('<<ComboboxSelected>>', self.load_scenario_results)
        
        ttk.Button(top_frame, text="🔄 Refresh", command=self.refresh_scenarios).pack(side='left', padx=5)
        
        # Bottom: Results display
        bottom_frame = ttk.Frame(self.tab_results)
        bottom_frame.pack(fill='both', expand=True, padx=5, pady=5)
        
        self.results_text = ScrolledText(bottom_frame, width=100, height=30, wrap=tk.WORD, font=('Courier', 10))
        self.results_text.pack(fill='both', expand=True)
        
        # Load scenarios
        self.refresh_scenarios()
        
    def create_compare_tab(self):
        """Create the scenario comparison tab."""
        # Top: Controls
        top_frame = ttk.Frame(self.tab_compare)
        top_frame.pack(fill='x', padx=5, pady=5)
        
        ttk.Label(top_frame, text="Scenario Group:").pack(side='left', padx=5)
        self.compare_group_var = tk.StringVar()
        self.compare_combo = ttk.Combobox(top_frame, textvariable=self.compare_group_var, width=30, state='readonly',
                                         values=[
                                             "01_coop_vs_selfish",
                                             "02_grid_sizes",
                                             "03_hunter_counts",
                                             "04_prey_policies",
                                             "05_boundaries",
                                             "06_epsilon",
                                             "07_state_modes"
                                         ])
        self.compare_combo.pack(side='left', padx=5)
        
        ttk.Label(top_frame, text="Metric:").pack(side='left', padx=5)
        self.metric_var = tk.StringVar(value="success_rate")
        metric_combo = ttk.Combobox(top_frame, textvariable=self.metric_var, width=20, state='readonly',
                                    values=["success_rate", "avg_steps_success", "avg_reward"])
        metric_combo.pack(side='left', padx=5)
        
        ttk.Button(top_frame, text="📊 Generate Plot", command=self.generate_comparison_plot).pack(side='left', padx=5)
        
        # Bottom: Plot display
        self.compare_frame = ttk.Frame(self.tab_compare)
        self.compare_frame.pack(fill='both', expand=True, padx=5, pady=5)
        
    def run_experiment(self):
        """Run experiment in background thread."""
        if self.running:
            messagebox.showwarning("Warning", "Experiment already running!")
            return
        
        # Disable run button
        self.run_button.config(state='disabled', text="⏳ Running...")
        self.running = True
        
        # Clear output
        self.output_text.delete('1.0', tk.END)
        
        # Start experiment in thread
        thread = threading.Thread(target=self._run_experiment_thread, daemon=True)
        thread.start()
        
    def _run_experiment_thread(self):
        """Run experiment in background."""
        try:
            # Redirect stdout to GUI
            import io
            old_stdout = sys.stdout
            sys.stdout = io.StringIO()
            
            # Create config
            env_config = EnvConfig(
                width=self.grid_size_var.get(),
                height=self.grid_size_var.get(),
                n_hunters=self.hunters_var.get(),
                max_steps=self.max_steps_var.get(),
                prey_policy=self.prey_policy_var.get(),
                reward_mode=self.reward_mode_var.get(),
                torus=self.torus_var.get()
            )
            
            # Create unique name
            exp_name = f"custom_{env_config.width}x{env_config.height}_{env_config.n_hunters}h_{env_config.prey_policy}_{env_config.reward_mode}"
            if env_config.torus:
                exp_name += "_torus"
            else:
                exp_name += "_walls"
            
            save_path = os.path.join("results", "experiments", "custom", exp_name, "run_0_seed_42.json")
            
            # Run experiment
            result = run_complete_experiment(
                env_config=env_config,
                train_episodes=self.train_episodes_var.get(),
                eval_episodes=self.eval_episodes_var.get(),
                state_mode=self.state_mode_var.get(),
                seed=42,
                save_path=save_path,
                verbose=True
            )
            
            # Get output
            output = sys.stdout.getvalue()
            sys.stdout = old_stdout
            
            # Update GUI
            self.root.after(0, self._experiment_complete, output, result)
            
        except Exception as e:
            sys.stdout = old_stdout
            error_msg = f"Error: {str(e)}\n"
            import traceback
            error_msg += traceback.format_exc()
            self.root.after(0, self._experiment_error, error_msg)
    
    def _experiment_complete(self, output, result):
        """Update GUI when experiment completes."""
        self.output_text.insert('1.0', output)
        self.output_text.insert('end', "\n" + "="*70 + "\n")
        self.output_text.insert('end', "✅ EXPERIMENT COMPLETE!\n")
        self.output_text.insert('end', "="*70 + "\n")
        self.output_text.insert('end', f"Success Rate: {result.eval_metrics['success_rate']:.3f}\n")
        self.output_text.insert('end', f"Avg Steps: {result.eval_metrics['avg_steps_success']:.2f}\n")
        self.output_text.insert('end', f"Avg Reward: {result.eval_metrics['avg_reward']:.2f}\n")
        
        self.run_button.config(state='normal', text="▶ Run Experiment")
        self.running = False
        
        messagebox.showinfo("Complete", "Experiment completed successfully!")
        self.refresh_scenarios()
    
    def _experiment_error(self, error_msg):
        """Handle experiment error."""
        self.output_text.insert('1.0', error_msg)
        self.run_button.config(state='normal', text="▶ Run Experiment")
        self.running = False
        messagebox.showerror("Error", "Experiment failed! Check output for details.")
    
    def refresh_scenarios(self):
        """Refresh the list of available scenarios."""
        base_dir = "results/experiments"
        scenarios = []
        
        if os.path.exists(base_dir):
            for root, dirs, files in os.walk(base_dir):
                has_results = any(f.endswith("_config.json") for f in files)
                if has_results:
                    rel_path = os.path.relpath(root, base_dir)
                    scenarios.append(rel_path)
        
        self.scenario_combo['values'] = scenarios
        if scenarios:
            self.scenario_combo.current(0)
            self.load_scenario_results()
    
    def load_scenario_results(self, event=None):
        """Load and display results for selected scenario."""
        scenario = self.scenario_var.get()
        if not scenario:
            return
        
        scenario_path = os.path.join("results/experiments", scenario)
        results = load_scenario_results(scenario_path)
        
        self.results_text.delete('1.0', tk.END)
        
        if not results:
            self.results_text.insert('end', "No results found!")
            return
        
        # Display results
        self.results_text.insert('end', f"{'='*70}\n")
        self.results_text.insert('end', f"Scenario: {scenario}\n")
        self.results_text.insert('end', f"{'='*70}\n\n")
        self.results_text.insert('end', f"Number of Runs: {len(results)}\n\n")
        
        for i, result in enumerate(results):
            self.results_text.insert('end', f"Run {i} (seed {result.seed}):\n")
            self.results_text.insert('end', f"  Success Rate: {result.eval_metrics['success_rate']:.3f}\n")
            self.results_text.insert('end', f"  Avg Steps:    {result.eval_metrics['avg_steps_success']:.2f}\n")
            self.results_text.insert('end', f"  Avg Reward:   {result.eval_metrics['avg_reward']:.2f}\n")
            self.results_text.insert('end', "\n")
        
        # Overall statistics
        from experiments.metrics import MultiRunStats
        stats = MultiRunStats(results)
        summary = stats.get_summary()
        
        self.results_text.insert('end', f"{'-'*70}\n")
        self.results_text.insert('end', "Overall Statistics (Mean ± Std):\n")
        self.results_text.insert('end', f"{'-'*70}\n")
        
        sr = summary['success_rate']
        self.results_text.insert('end', f"Success Rate: {sr['mean']:.3f} ± {sr['std']:.3f}\n")
        
        if 'avg_steps_success' in summary:
            steps = summary['avg_steps_success']
            self.results_text.insert('end', f"Avg Steps:    {steps['mean']:.2f} ± {steps['std']:.2f}\n")
        
        reward = summary['avg_reward']
        self.results_text.insert('end', f"Avg Reward:   {reward['mean']:.2f} ± {reward['std']:.2f}\n")
    
    def generate_comparison_plot(self):
        """Generate and display comparison plot."""
        group = self.compare_group_var.get()
        if not group:
            messagebox.showwarning("Warning", "Please select a scenario group!")
            return
        
        metric = self.metric_var.get()
        
        # Clear previous plot
        for widget in self.compare_frame.winfo_children():
            widget.destroy()
        
        # Find scenarios in group
        base_dir = "results/experiments"
        group_path = os.path.join(base_dir, group)
        
        if not os.path.exists(group_path):
            messagebox.showerror("Error", f"Scenario group not found: {group}")
            return
        
        scenarios = []
        for item in os.listdir(group_path):
            item_path = os.path.join(group_path, item)
            if os.path.isdir(item_path):
                scenarios.append(os.path.join(group, item))
        
        if not scenarios:
            messagebox.showerror("Error", "No scenarios found in group!")
            return
        
        # Compare scenarios
        comparison = compare_scenarios(base_dir, scenarios)
        
        if not comparison:
            messagebox.showerror("Error", "Failed to load comparison data!")
            return
        
        # Get parameters
        varying_param, fixed_params = get_scenario_params(group)
        
        # Create plot
        fig = plt.Figure(figsize=(12, 7))
        ax = fig.add_subplot(111)
        
        scenario_names = list(comparison.keys())
        means = [comparison[s][metric]['mean'] for s in scenario_names]
        stds = [comparison[s][metric]['std'] for s in scenario_names]
        
        x = range(len(scenario_names))
        bars = ax.bar(x, means, yerr=stds, capsize=5, color='#3498db', alpha=0.7, edgecolor='black', linewidth=1.5)
        
        ax.set_xticks(x)
        labels = [s.split('\\')[-1].replace('_', ' ').title() for s in scenario_names]
        ax.set_xticklabels(labels, rotation=45, ha='right')
        
        metric_labels = {
            'success_rate': 'Success Rate',
            'avg_steps_success': 'Average Steps to Capture',
            'avg_reward': 'Average Reward'
        }
        ax.set_ylabel(metric_labels.get(metric, metric), fontweight='bold')
        ax.set_title(f'Comparison: {varying_param}', fontweight='bold', pad=20)
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add parameter box
        if fixed_params:
            param_text = "Fixed Parameters:\n" + "─" * 30 + "\n"
            for key, value in fixed_params.items():
                param_text += f"{key}: {value}\n"
            
            props = dict(boxstyle='round,pad=0.8', facecolor='wheat', alpha=0.8, edgecolor='black', linewidth=2)
            ax.text(0.98, 0.98, param_text.strip(), transform=ax.transAxes,
                    fontsize=9, verticalalignment='top', horizontalalignment='right',
                    bbox=props, family='monospace', fontweight='bold')
        
        # Display in GUI
        canvas = FigureCanvasTkAgg(fig, master=self.compare_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill='both', expand=True)


def main():
    """Launch the GUI."""
    root = tk.Tk()
    
    # Set style
    style = ttk.Style()
    style.theme_use('clam')
    
    app = ExperimentGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
