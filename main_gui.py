# predator_prey_rl/main_gui.py
"""
Main GUI Application - Single Entry Point
Launch with: python main_gui.py

Features:
- Run experiments with configurable seeds
- Run all default experiments (7 scenarios)
- Watch live episodes with Pygame
- Compare scenarios with custom parameters
- View results and statistics
"""

import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
import threading
import os
import sys
import time
import numpy as np
from PIL import Image, ImageTk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# Import project modules
from utils.constants import EnvConfig
from agents.q_agent import QAgent, QConfig
from env.environment import Environment
from experiments.train_with_metrics import run_complete_experiment
from experiments.analyze_results import load_scenario_results, compare_scenarios
from experiments.scenarios import ExperimentScenarios  # For running all scenarios
from visualization.enhanced_plots import plot_comparison_with_params, get_scenario_params
from render.pygame_render import PygameRenderer  # FIXED IMPORT!


class MainGUI:
    """Main GUI application for Predator-Prey RL."""
    
    def __init__(self, root):
        self.root = root
        self.root.title("Predator-Prey RL - Interactive Experiment Tool")
        self.root.geometry("1400x900")
        
        # State
        self.running = False
        self.running_all = False  # NEW: Track if running all experiments
        self.trained_agents = None
        self.last_env_config = None
        self.last_state_mode = "simple"
        
        # Create UI
        self.create_menu()
        self.create_widgets()
        
    def create_menu(self):
        """Create menu bar."""
        menubar = tk.Menu(self.root)
        self.root.config(menu=menubar)
        
        # File menu
        file_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="File", menu=file_menu)
        file_menu.add_command(label="Refresh Results", command=self.refresh_scenarios)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self.root.quit)
        
        # Help menu
        help_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Help", menu=help_menu)
        help_menu.add_command(label="About", command=self.show_about)
        
    def create_widgets(self):
        """Create all GUI widgets."""
        # Create notebook (tabs)
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill='both', expand=True, padx=5, pady=5)
        
        # Tab 1: Run Experiment
        self.tab_experiment = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_experiment, text="🔬 Run Experiment")
        self.create_experiment_tab()
        
        # Tab 2: Watch Episode
        self.tab_watch = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_watch, text="👁️ Watch Episode")
        self.create_watch_tab()
        
        # Tab 3: View Results
        self.tab_results = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_results, text="📊 View Results")
        self.create_results_tab()
        
        # Tab 4: Quick Compare
        self.tab_compare_quick = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_compare_quick, text="📈 Quick Compare")
        self.create_quick_compare_tab()
        
        # Tab 5: Custom Compare
        self.tab_compare_custom = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_compare_custom, text="⚙️ Custom Compare")
        self.create_custom_compare_tab()
        
    def create_experiment_tab(self):
        """Create the experiment configuration tab."""
        # Left panel: Configuration
        left_frame = ttk.LabelFrame(self.tab_experiment, text="Configuration", padding=10)
        left_frame.grid(row=0, column=0, sticky='nsew', padx=5, pady=5)
        
        row = 0
        
        # Grid Size
        ttk.Label(left_frame, text="Grid Size:").grid(row=row, column=0, sticky='w', pady=2)
        self.grid_size_var = tk.IntVar(value=8)
        ttk.Spinbox(left_frame, from_=4, to=12, textvariable=self.grid_size_var, width=10).grid(row=row, column=1, pady=2)
        row += 1
        
        # Hunters
        ttk.Label(left_frame, text="Hunters:").grid(row=row, column=0, sticky='w', pady=2)
        self.hunters_var = tk.IntVar(value=2)
        ttk.Spinbox(left_frame, from_=1, to=5, textvariable=self.hunters_var, width=10).grid(row=row, column=1, pady=2)
        row += 1
        
        # Max Steps
        ttk.Label(left_frame, text="Max Steps:").grid(row=row, column=0, sticky='w', pady=2)
        self.max_steps_var = tk.IntVar(value=80)
        ttk.Spinbox(left_frame, from_=20, to=200, increment=10, textvariable=self.max_steps_var, width=10).grid(row=row, column=1, pady=2)
        row += 1
        
        # Prey Policy
        ttk.Label(left_frame, text="Prey Policy:").grid(row=row, column=0, sticky='w', pady=2)
        self.prey_policy_var = tk.StringVar(value="random")
        ttk.Combobox(left_frame, textvariable=self.prey_policy_var, 
                    values=["random", "flee"], state='readonly', width=10).grid(row=row, column=1, pady=2)
        row += 1
        
        # Reward Mode
        ttk.Label(left_frame, text="Reward Mode:").grid(row=row, column=0, sticky='w', pady=2)
        self.reward_mode_var = tk.StringVar(value="cooperative")
        ttk.Combobox(left_frame, textvariable=self.reward_mode_var,
                    values=["cooperative", "selfish"], state='readonly', width=10).grid(row=row, column=1, pady=2)
        row += 1
        
        # Boundary
        ttk.Label(left_frame, text="Boundary:").grid(row=row, column=0, sticky='w', pady=2)
        self.torus_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(left_frame, text="Torus", variable=self.torus_var).grid(row=row, column=1, sticky='w', pady=2)
        row += 1
        
        # State Mode
        ttk.Label(left_frame, text="State Mode:").grid(row=row, column=0, sticky='w', pady=2)
        self.state_mode_var = tk.StringVar(value="simple")
        ttk.Combobox(left_frame, textvariable=self.state_mode_var,
                    values=["simple", "enhanced", "global"], state='readonly', width=10).grid(row=row, column=1, pady=2)
        row += 1
        
        ttk.Separator(left_frame, orient='horizontal').grid(row=row, column=0, columnspan=2, sticky='ew', pady=10)
        row += 1
        
        # Training Episodes
        ttk.Label(left_frame, text="Train Episodes:").grid(row=row, column=0, sticky='w', pady=2)
        self.train_episodes_var = tk.IntVar(value=3000)
        ttk.Spinbox(left_frame, from_=500, to=100000, increment=500, textvariable=self.train_episodes_var, width=10).grid(row=row, column=1, pady=2)
        row += 1
        
        # Eval Episodes
        ttk.Label(left_frame, text="Eval Episodes:").grid(row=row, column=0, sticky='w', pady=2)
        self.eval_episodes_var = tk.IntVar(value=300)
        ttk.Spinbox(left_frame, from_=100, to=1000, increment=100, textvariable=self.eval_episodes_var, width=10).grid(row=row, column=1, pady=2)
        row += 1
        
        ttk.Separator(left_frame, orient='horizontal').grid(row=row, column=0, columnspan=2, sticky='ew', pady=10)
        row += 1
        
        # SEED CONFIGURATION
        ttk.Label(left_frame, text="Seed Mode:", font=('', 10, 'bold')).grid(row=row, column=0, sticky='w', pady=2)
        row += 1
        
        self.seed_mode_var = tk.StringVar(value="fixed")
        ttk.Radiobutton(left_frame, text="Fixed Seed", variable=self.seed_mode_var, 
                       value="fixed").grid(row=row, column=0, sticky='w', pady=2)
        row += 1
        
        seed_frame = ttk.Frame(left_frame)
        seed_frame.grid(row=row, column=0, columnspan=2, sticky='w', pady=2)
        ttk.Label(seed_frame, text="  Seed:").pack(side='left')
        self.seed_var = tk.IntVar(value=42)
        ttk.Spinbox(seed_frame, from_=0, to=999999, textvariable=self.seed_var, width=10).pack(side='left', padx=5)
        row += 1
        
        ttk.Radiobutton(left_frame, text="Random Seed (time-based)", variable=self.seed_mode_var,
                       value="random").grid(row=row, column=0, columnspan=2, sticky='w', pady=2)
        row += 1
        
        ttk.Separator(left_frame, orient='horizontal').grid(row=row, column=0, columnspan=2, sticky='ew', pady=10)
        row += 1
        
        # Run button
        self.run_button = ttk.Button(left_frame, text="▶ Run Experiment", 
                                     command=self.run_experiment)
        self.run_button.grid(row=row, column=0, columnspan=2, pady=5, sticky='ew')
        row += 1
        
        # NEW: Run All Default Experiments button
        self.run_all_button = ttk.Button(left_frame, text="🚀 Run All Default Experiments (7 scenarios)", 
                                         command=self.run_all_experiments,
                                         style='Accent.TButton')
        self.run_all_button.grid(row=row, column=0, columnspan=2, pady=5, sticky='ew')
        row += 1
        
        ttk.Label(left_frame, text="(This will run all 7 standard scenarios\nwith 3 seeds each - takes time!)",
                 font=('', 8), foreground='gray').grid(row=row, column=0, columnspan=2, pady=2)
        
        # Right panel: Output
        right_frame = ttk.LabelFrame(self.tab_experiment, text="Output", padding=10)
        right_frame.grid(row=0, column=1, sticky='nsew', padx=5, pady=5)
        
        self.output_text = scrolledtext.ScrolledText(right_frame, width=80, height=40, wrap=tk.WORD)
        self.output_text.pack(fill='both', expand=True)
        
        # Configure grid weights
        self.tab_experiment.grid_columnconfigure(1, weight=1)
        self.tab_experiment.grid_rowconfigure(0, weight=1)
    
    def create_watch_tab(self):
        """Create the watch episode tab."""
        # Top: Controls
        top_frame = ttk.Frame(self.tab_watch)
        top_frame.pack(fill='x', padx=10, pady=10)
        
        ttk.Label(top_frame, text="Watch trained agents in action!", 
                 font=('', 12, 'bold')).pack(pady=5)
        
        ttk.Label(top_frame, text="First run an experiment, then click below to watch an episode.").pack(pady=2)
        
        btn_frame = ttk.Frame(top_frame)
        btn_frame.pack(pady=10)
        
        self.watch_button = ttk.Button(btn_frame, text="🎬 Watch Episode (Pygame)", 
                                       command=self.watch_episode, state='disabled')
        self.watch_button.pack(side='left', padx=5)
        
        ttk.Label(btn_frame, text="  Episodes to watch:").pack(side='left', padx=5)
        self.watch_episodes_var = tk.IntVar(value=3)
        ttk.Spinbox(btn_frame, from_=1, to=10, textvariable=self.watch_episodes_var, 
                   width=5).pack(side='left')
        
        # Bottom: Info
        info_frame = ttk.LabelFrame(self.tab_watch, text="Information", padding=10)
        info_frame.pack(fill='both', expand=True, padx=10, pady=10)
        
        self.watch_info_text = scrolledtext.ScrolledText(info_frame, width=100, height=30, wrap=tk.WORD)
        self.watch_info_text.pack(fill='both', expand=True)
        
        self.watch_info_text.insert('end', "No agents trained yet.\n\n")
        self.watch_info_text.insert('end', "1. Go to 'Run Experiment' tab\n")
        self.watch_info_text.insert('end', "2. Configure and run an experiment\n")
        self.watch_info_text.insert('end', "3. Come back here to watch episodes!\n")
    
    def create_results_tab(self):
        """Create results viewing tab."""
        top_frame = ttk.Frame(self.tab_results)
        top_frame.pack(fill='x', padx=5, pady=5)
        
        ttk.Label(top_frame, text="Scenario:").pack(side='left', padx=5)
        self.scenario_var = tk.StringVar()
        self.scenario_combo = ttk.Combobox(top_frame, textvariable=self.scenario_var, 
                                          width=60, state='readonly')
        self.scenario_combo.pack(side='left', padx=5, fill='x', expand=True)
        self.scenario_combo.bind('<<ComboboxSelected>>', self.load_scenario_results)
        
        ttk.Button(top_frame, text="🔄 Refresh", command=self.refresh_scenarios).pack(side='left', padx=5)
        
        self.results_text = scrolledtext.ScrolledText(self.tab_results, width=120, height=40, 
                                                     wrap=tk.WORD, font=('Courier', 10))
        self.results_text.pack(fill='both', expand=True, padx=5, pady=5)
        
        self.refresh_scenarios()
    
    def create_quick_compare_tab(self):
        """Create quick comparison tab with scrollable plot area."""
        top_frame = ttk.Frame(self.tab_compare_quick)
        top_frame.pack(fill='x', padx=10, pady=10)
        
        ttk.Label(top_frame, text="Quick comparison of predefined scenario groups", 
                font=('', 11, 'bold')).pack(pady=5)
        
        ttk.Label(top_frame, text="Note: You need to run 'Run All Default Experiments' first to have data!", 
                font=('', 9), foreground='red').pack(pady=2)
        
        controls_frame = ttk.Frame(top_frame)
        controls_frame.pack(pady=5)
        
        ttk.Label(controls_frame, text="Group:").pack(side='left', padx=5)
        self.quick_group_var = tk.StringVar()
        ttk.Combobox(controls_frame, textvariable=self.quick_group_var, width=30, state='readonly',
                    values=[
                        "01_coop_vs_selfish",
                        "02_grid_sizes",
                        "03_hunter_counts",
                        "04_prey_policies",
                        "05_boundaries",
                        "06_epsilon",
                        "07_state_modes"
                    ]).pack(side='left', padx=5)
        
        ttk.Label(controls_frame, text="Metric:").pack(side='left', padx=5)
        self.quick_metric_var = tk.StringVar(value="success_rate")
        ttk.Combobox(controls_frame, textvariable=self.quick_metric_var, width=20, state='readonly',
                    values=["success_rate", "avg_steps_success", "avg_reward"]).pack(side='left', padx=5)
        
        ttk.Button(controls_frame, text="📊 Generate Plot", 
                command=self.generate_quick_comparison).pack(side='left', padx=10)
        
        # FIXED: Add scrollable canvas for plot
        plot_container = ttk.Frame(self.tab_compare_quick)
        plot_container.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Create canvas and scrollbars
        self.quick_canvas = tk.Canvas(plot_container, bg='white')
        v_scroll = ttk.Scrollbar(plot_container, orient='vertical', command=self.quick_canvas.yview)
        h_scroll = ttk.Scrollbar(plot_container, orient='horizontal', command=self.quick_canvas.xview)
        
        self.quick_canvas.configure(yscrollcommand=v_scroll.set, xscrollcommand=h_scroll.set)
        
        # Pack scrollbars and canvas
        v_scroll.pack(side='right', fill='y')
        h_scroll.pack(side='bottom', fill='x')
        self.quick_canvas.pack(side='left', fill='both', expand=True)
        
        # Frame inside canvas for plot
        self.quick_compare_frame = ttk.Frame(self.quick_canvas)
        self.quick_canvas_window = self.quick_canvas.create_window((0, 0), window=self.quick_compare_frame, anchor='nw')
        
        # Bind resize event
        self.quick_compare_frame.bind('<Configure>', 
                                    lambda e: self.quick_canvas.configure(scrollregion=self.quick_canvas.bbox('all')))
    
    def create_custom_compare_tab(self):
        """Create custom comparison tab with scrollable plot area."""
        # Top: Instructions
        top_frame = ttk.Frame(self.tab_compare_custom)
        top_frame.pack(fill='x', padx=10, pady=10)
        
        ttk.Label(top_frame, text="Custom Scenario Comparison", 
                font=('', 12, 'bold')).pack(pady=5)
        ttk.Label(top_frame, text="Select ONE varying parameter with 2+ values, and fixed values for all others.").pack()
        ttk.Label(top_frame, text="Then run experiments with those parameters in Tab 1 before comparing.", 
                foreground='blue').pack()
        
        # Middle: Parameter selection
        params_frame = ttk.LabelFrame(self.tab_compare_custom, text="Parameters", padding=10)
        params_frame.pack(fill='x', padx=10, pady=10)
        
        # We'll create a grid of parameters
        self.custom_params = {}
        param_row = 0
        
        # Grid Size
        ttk.Label(params_frame, text="Grid Size:", font=('', 10, 'bold')).grid(row=param_row, column=0, sticky='w', pady=5)
        self.custom_params['grid_size'] = {
            'vary': tk.BooleanVar(value=False),
            'values': []
        }
        ttk.Checkbutton(params_frame, text="Vary", variable=self.custom_params['grid_size']['vary'],
                    command=self.update_custom_compare_state).grid(row=param_row, column=1, pady=5)
        
        grid_frame = ttk.Frame(params_frame)
        grid_frame.grid(row=param_row, column=2, sticky='w', pady=5)
        for size in [6, 8, 10]:
            var = tk.BooleanVar(value=(size == 8))
            ttk.Checkbutton(grid_frame, text=str(size), variable=var).pack(side='left', padx=2)
            self.custom_params['grid_size']['values'].append((size, var))
        param_row += 1
        
        # Hunters
        ttk.Label(params_frame, text="Hunters:", font=('', 10, 'bold')).grid(row=param_row, column=0, sticky='w', pady=5)
        self.custom_params['hunters'] = {
            'vary': tk.BooleanVar(value=False),
            'values': []
        }
        ttk.Checkbutton(params_frame, text="Vary", variable=self.custom_params['hunters']['vary'],
                    command=self.update_custom_compare_state).grid(row=param_row, column=1, pady=5)
        
        hunters_frame = ttk.Frame(params_frame)
        hunters_frame.grid(row=param_row, column=2, sticky='w', pady=5)
        for n in [2, 3, 4]:
            var = tk.BooleanVar(value=(n == 2))
            ttk.Checkbutton(hunters_frame, text=str(n), variable=var).pack(side='left', padx=2)
            self.custom_params['hunters']['values'].append((n, var))
        param_row += 1
        
        # Prey Policy
        ttk.Label(params_frame, text="Prey Policy:", font=('', 10, 'bold')).grid(row=param_row, column=0, sticky='w', pady=5)
        self.custom_params['prey_policy'] = {
            'vary': tk.BooleanVar(value=False),
            'values': []
        }
        ttk.Checkbutton(params_frame, text="Vary", variable=self.custom_params['prey_policy']['vary'],
                    command=self.update_custom_compare_state).grid(row=param_row, column=1, pady=5)
        
        prey_frame = ttk.Frame(params_frame)
        prey_frame.grid(row=param_row, column=2, sticky='w', pady=5)
        for policy in ['random', 'flee']:
            var = tk.BooleanVar(value=(policy == 'random'))
            ttk.Checkbutton(prey_frame, text=policy.title(), variable=var).pack(side='left', padx=2)
            self.custom_params['prey_policy']['values'].append((policy, var))
        param_row += 1
        
        # Reward Mode
        ttk.Label(params_frame, text="Reward Mode:", font=('', 10, 'bold')).grid(row=param_row, column=0, sticky='w', pady=2)
        self.custom_params['reward_mode'] = {
            'vary': tk.BooleanVar(value=False),
            'values': []
        }
        ttk.Checkbutton(params_frame, text="Vary", variable=self.custom_params['reward_mode']['vary'],
                    command=self.update_custom_compare_state).grid(row=param_row, column=1, pady=5)
        
        reward_frame = ttk.Frame(params_frame)
        reward_frame.grid(row=param_row, column=2, sticky='w', pady=5)
        for mode in ['cooperative', 'selfish']:
            var = tk.BooleanVar(value=(mode == 'cooperative'))
            ttk.Checkbutton(reward_frame, text=mode.title(), variable=var).pack(side='left', padx=2)
            self.custom_params['reward_mode']['values'].append((mode, var))
        param_row += 1
        
        # Boundary
        ttk.Label(params_frame, text="Boundary:", font=('', 10, 'bold')).grid(row=param_row, column=0, sticky='w', pady=5)
        self.custom_params['boundary'] = {
            'vary': tk.BooleanVar(value=False),
            'values': []
        }
        ttk.Checkbutton(params_frame, text="Vary", variable=self.custom_params['boundary']['vary'],
                    command=self.update_custom_compare_state).grid(row=param_row, column=1, pady=5)
        
        boundary_frame = ttk.Frame(params_frame)
        boundary_frame.grid(row=param_row, column=2, sticky='w', pady=5)
        for bnd in ['walls', 'torus']:
            var = tk.BooleanVar(value=(bnd == 'walls'))
            ttk.Checkbutton(boundary_frame, text=bnd.title(), variable=var).pack(side='left', padx=2)
            self.custom_params['boundary']['values'].append((bnd, var))
        param_row += 1
        
        # State Mode
        ttk.Label(params_frame, text="State Mode:", font=('', 10, 'bold')).grid(row=param_row, column=0, sticky='w', pady=5)
        self.custom_params['state_mode'] = {
            'vary': tk.BooleanVar(value=False),
            'values': []
        }
        ttk.Checkbutton(params_frame, text="Vary", variable=self.custom_params['state_mode']['vary'],
                    command=self.update_custom_compare_state).grid(row=param_row, column=1, pady=5)
        
        state_frame = ttk.Frame(params_frame)
        state_frame.grid(row=param_row, column=2, sticky='w', pady=5)
        for mode in ['simple', 'enhanced']:
            var = tk.BooleanVar(value=(mode == 'simple'))
            ttk.Checkbutton(state_frame, text=mode.title(), variable=var).pack(side='left', padx=2)
            self.custom_params['state_mode']['values'].append((mode, var))
        param_row += 1
        
        # Generate button
        btn_frame = ttk.Frame(self.tab_compare_custom)
        btn_frame.pack(fill='x', padx=10, pady=10)
        
        ttk.Label(btn_frame, text="Metric:").pack(side='left', padx=5)
        self.custom_metric_var = tk.StringVar(value="success_rate")
        ttk.Combobox(btn_frame, textvariable=self.custom_metric_var, width=20, state='readonly',
                    values=["success_rate", "avg_steps_success", "avg_reward"]).pack(side='left', padx=5)
        
        ttk.Button(btn_frame, text="📊 Generate Custom Comparison", 
                command=self.generate_custom_comparison).pack(side='left', padx=10)
        
        # FIXED: Add scrollable canvas for plot
        plot_container = ttk.Frame(self.tab_compare_custom)
        plot_container.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Create canvas and scrollbars
        self.custom_canvas = tk.Canvas(plot_container, bg='white')
        v_scroll = ttk.Scrollbar(plot_container, orient='vertical', command=self.custom_canvas.yview)
        h_scroll = ttk.Scrollbar(plot_container, orient='horizontal', command=self.custom_canvas.xview)
        
        self.custom_canvas.configure(yscrollcommand=v_scroll.set, xscrollcommand=h_scroll.set)
        
        # Pack scrollbars and canvas
        v_scroll.pack(side='right', fill='y')
        h_scroll.pack(side='bottom', fill='x')
        self.custom_canvas.pack(side='left', fill='both', expand=True)
        
        # Frame inside canvas for plot
        self.custom_compare_frame = ttk.Frame(self.custom_canvas)
        self.custom_canvas_window = self.custom_canvas.create_window((0, 0), window=self.custom_compare_frame, anchor='nw')
        
        # Bind resize event
        self.custom_compare_frame.bind('<Configure>', 
                                    lambda e: self.custom_canvas.configure(scrollregion=self.custom_canvas.bbox('all')))
    
    def update_custom_compare_state(self):
        """Update checkboxes based on vary selections."""
        vary_count = sum(1 for p in self.custom_params.values() if p['vary'].get())
        
        if vary_count >= 1:
            for param_name, param_data in self.custom_params.items():
                if not param_data['vary'].get():
                    selected_count = sum(1 for val, var in param_data['values'] if var.get())
                    if selected_count != 1:
                        for i, (val, var) in enumerate(param_data['values']):
                            var.set(i == 0)
    
    def get_seed(self):
        """Get seed based on mode."""
        if self.seed_mode_var.get() == "random":
            return int(time.time() * 1000) % 1000000
        else:
            return self.seed_var.get()
    
    def run_experiment(self):
        """Run experiment with configured seed."""
        if self.running or self.running_all:
            messagebox.showwarning("Warning", "Experiment already running!")
            return
        
        self.run_button.config(state='disabled', text="⏳ Running...")
        self.running = True
        self.output_text.delete('1.0', tk.END)
        
        thread = threading.Thread(target=self._run_experiment_thread, daemon=True)
        thread.start()
    
    def run_all_experiments(self):
        """Run all default experiments (7 scenarios)."""
        if self.running or self.running_all:
            messagebox.showwarning("Warning", "Experiment already running!")
            return
        
        # Confirm with user
        result = messagebox.askyesno(
            "Run All Experiments",
            "This will run all 7 default scenarios:\n\n"
            "1. Cooperative vs Selfish\n"
            "2. Grid Sizes (6x6, 8x8, 10x10)\n"
            "3. Hunter Counts (2, 3, 4)\n"
            "4. Prey Policies (random, flee)\n"
            "5. Boundaries (walls, torus)\n"
            "6. Epsilon Schedules (3 variants)\n"
            "7. State Modes (simple, enhanced)\n\n"
            "Each scenario: 3 runs × 5000 episodes\n"
            "Estimated time: 2-3 hours\n\n"
            "Continue?"
        )
        
        if not result:
            return
        
        self.run_all_button.config(state='disabled', text="⏳ Running All Scenarios...")
        self.run_button.config(state='disabled')
        self.running_all = True
        self.output_text.delete('1.0', tk.END)
        
        thread = threading.Thread(target=self._run_all_experiments_thread, daemon=True)
        thread.start()
    
    def _run_experiment_thread(self):
        """Background experiment execution."""
        try:
            import io
            old_stdout = sys.stdout
            sys.stdout = io.StringIO()
            
            seed = self.get_seed()
            
            env_config = EnvConfig(
                width=self.grid_size_var.get(),
                height=self.grid_size_var.get(),
                n_hunters=self.hunters_var.get(),
                max_steps=self.max_steps_var.get(),
                prey_policy=self.prey_policy_var.get(),
                reward_mode=self.reward_mode_var.get(),
                torus=self.torus_var.get()
            )
            
            state_mode = self.state_mode_var.get()
            
            self.last_env_config = env_config
            self.last_state_mode = state_mode
            
            # Custom experiments go to 'custom' folder
            exp_name = f"custom_{env_config.width}x{env_config.height}_{env_config.n_hunters}h_{env_config.prey_policy}_{env_config.reward_mode}"
            exp_name += f"_{'torus' if env_config.torus else 'walls'}_{state_mode}_seed{seed}"
            
            save_path = os.path.join("results", "experiments", "custom", exp_name, "run_0.json")
            
            result = run_complete_experiment(
                env_config=env_config,
                train_episodes=self.train_episodes_var.get(),
                eval_episodes=self.eval_episodes_var.get(),
                state_mode=state_mode,
                seed=seed,
                save_path=save_path,
                verbose=True
            )
            
            # Train agents for watching
            from experiments.train_with_metrics import train_with_metrics
            env_train = Environment(env_config, seed=seed)
            self.trained_agents, _ = train_with_metrics(
                env_train,
                episodes=self.train_episodes_var.get(),
                state_mode=state_mode,
                verbose=False
            )
            
            output = sys.stdout.getvalue()
            sys.stdout = old_stdout
            
            self.root.after(0, self._experiment_complete, output, result, seed)
            
        except Exception as e:
            sys.stdout = old_stdout
            error_msg = f"Error: {str(e)}\n"
            import traceback
            error_msg += traceback.format_exc()
            self.root.after(0, self._experiment_error, error_msg)
    
    def _run_all_experiments_thread(self):
        """Run all default scenarios."""
        try:
            import io
            old_stdout = sys.stdout
            sys.stdout = io.StringIO()
            
            # Create scenarios runner
            scenarios = ExperimentScenarios(base_dir="results/experiments")
            
            # Run all scenarios (this uses the default 7 scenarios)
            scenarios.run_all_scenarios(n_runs=3, episodes=5000, verbose=True)
            
            output = sys.stdout.getvalue()
            sys.stdout = old_stdout
            
            self.root.after(0, self._all_experiments_complete, output)
            
        except Exception as e:
            sys.stdout = old_stdout
            error_msg = f"Error: {str(e)}\n"
            import traceback
            error_msg += traceback.format_exc()
            self.root.after(0, self._all_experiments_error, error_msg)
    
    def _experiment_complete(self, output, result, seed):
        """Handle experiment completion."""
        self.output_text.insert('1.0', output)
        self.output_text.insert('end', "\n" + "="*70 + "\n")
        self.output_text.insert('end', "✅ EXPERIMENT COMPLETE!\n")
        self.output_text.insert('end', "="*70 + "\n")
        self.output_text.insert('end', f"Seed: {seed}\n")
        self.output_text.insert('end', f"Success Rate: {result.eval_metrics['success_rate']:.3f}\n")
        self.output_text.insert('end', f"Avg Steps: {result.eval_metrics['avg_steps_success']:.2f}\n")
        self.output_text.insert('end', f"Avg Reward: {result.eval_metrics['avg_reward']:.2f}\n")
        self.output_text.insert('end', f"\nSaved to: results/experiments/custom/\n")
        
        self.run_button.config(state='normal', text="▶ Run Experiment")
        self.running = False
        
        # Enable watch button
        self.watch_button.config(state='normal')
        self.watch_info_text.delete('1.0', tk.END)
        self.watch_info_text.insert('end', f"✅ Agents trained successfully!\n\n")
        self.watch_info_text.insert('end', f"Configuration:\n")
        self.watch_info_text.insert('end', f"  Grid: {self.last_env_config.width}×{self.last_env_config.height}\n")
        self.watch_info_text.insert('end', f"  Hunters: {self.last_env_config.n_hunters}\n")
        self.watch_info_text.insert('end', f"  Prey: {self.last_env_config.prey_policy}\n")
        self.watch_info_text.insert('end', f"  State: {self.last_state_mode}\n")
        self.watch_info_text.insert('end', f"  Seed: {seed}\n\n")
        self.watch_info_text.insert('end', f"Click 'Watch Episode' to see agents in action!\n")
        
        messagebox.showinfo("Complete", f"Experiment completed!\nSeed: {seed}")
        self.refresh_scenarios()
    
    def _all_experiments_complete(self, output):
        """Handle all experiments completion."""
        self.output_text.insert('1.0', output)
        self.output_text.insert('end', "\n" + "="*70 + "\n")
        self.output_text.insert('end', "✅ ALL EXPERIMENTS COMPLETE!\n")
        self.output_text.insert('end', "="*70 + "\n")
        self.output_text.insert('end', "Results saved to: results/experiments/\n")
        self.output_text.insert('end', "You can now use the 'Quick Compare' tab!\n")
        
        self.run_all_button.config(state='normal', text="🚀 Run All Default Experiments (7 scenarios)")
        self.run_button.config(state='normal')
        self.running_all = False
        
        messagebox.showinfo("Complete", 
                          "All experiments completed!\n\n"
                          "Go to 'Quick Compare' tab to visualize results.")
        self.refresh_scenarios()
    
    def _experiment_error(self, error_msg):
        """Handle experiment error."""
        self.output_text.insert('1.0', error_msg)
        self.run_button.config(state='normal', text="▶ Run Experiment")
        self.running = False
        messagebox.showerror("Error", "Experiment failed! Check output.")
    
    def _all_experiments_error(self, error_msg):
        """Handle all experiments error."""
        self.output_text.insert('1.0', error_msg)
        self.run_all_button.config(state='normal', text="🚀 Run All Default Experiments (7 scenarios)")
        self.run_button.config(state='normal')
        self.running_all = False
        messagebox.showerror("Error", "Experiments failed! Check output.")
    
    def watch_episode(self):
        """Watch trained agents using Pygame."""
        if not self.trained_agents or not self.last_env_config:
            messagebox.showerror("Error", "No trained agents! Run an experiment first.")
            return
        
        thread = threading.Thread(target=self._watch_episode_thread, daemon=True)
        thread.start()
    
    def _watch_episode_thread(self):
        """Watch episodes in background."""
        try:
            env = Environment(self.last_env_config, seed=999)
            renderer = PygameRenderer(env.cfg.width, env.cfg.height)
            
            n_episodes = self.watch_episodes_var.get()
            
            for ep in range(n_episodes):
                obs = env.reset()
                
                # Initial render
                if not renderer.handle_events():
                    break
                renderer.draw(obs['hunters'], obs['prey'], obs['step'], 
                             info_text=f"Episode {ep+1}/{n_episodes}")
                
                done = False
                while not done:
                    # Check events
                    if not renderer.handle_events():
                        renderer.close()
                        return
                    
                    from utils.state import state_from_obs
                    states = [
                        state_from_obs(obs, i, mode=self.last_state_mode,
                                     grid_width=env.cfg.width,
                                     grid_height=env.cfg.height)
                        for i in range(env.cfg.n_hunters)
                    ]
                    actions = [self.trained_agents[i].act(states[i], training=False) 
                              for i in range(env.cfg.n_hunters)]
                    
                    obs, rewards, done, info = env.step(actions)
                    
                    # Render
                    status = "CAPTURED!" if info.get('capture') else "Hunting..."
                    renderer.draw(obs['hunters'], obs['prey'], obs['step'],
                                info_text=f"Episode {ep+1}/{n_episodes} - {status}")
                    
                    if done:
                        time.sleep(1.5)  # Pause to show result
            
            renderer.close()
            
        except Exception as e:
            print(f"Error watching episode: {e}")
            import traceback
            traceback.print_exc()
    
    def refresh_scenarios(self):
        """Refresh scenario list."""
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
        """Load and display scenario results."""
        scenario = self.scenario_var.get()
        if not scenario:
            return
        
        scenario_path = os.path.join("results/experiments", scenario)
        results = load_scenario_results(scenario_path)
        
        self.results_text.delete('1.0', tk.END)
        
        if not results:
            self.results_text.insert('end', "No results found!")
            return
        
        self.results_text.insert('end', f"{'='*70}\n")
        self.results_text.insert('end', f"Scenario: {scenario}\n")
        self.results_text.insert('end', f"{'='*70}\n\n")
        self.results_text.insert('end', f"Runs: {len(results)}\n\n")
        
        for i, result in enumerate(results):
            self.results_text.insert('end', f"Run {i} (seed {result.seed}):\n")
            self.results_text.insert('end', f"  Success: {result.eval_metrics['success_rate']:.3f}\n")
            self.results_text.insert('end', f"  Steps:   {result.eval_metrics['avg_steps_success']:.2f}\n")
            self.results_text.insert('end', f"  Reward:  {result.eval_metrics['avg_reward']:.2f}\n\n")
        
        from experiments.metrics import MultiRunStats
        stats = MultiRunStats(results)
        summary = stats.get_summary()
        
        self.results_text.insert('end', f"{'-'*70}\n")
        self.results_text.insert('end', "Statistics (Mean ± Std):\n")
        self.results_text.insert('end', f"{'-'*70}\n")
        
        sr = summary['success_rate']
        self.results_text.insert('end', f"Success: {sr['mean']:.3f} ± {sr['std']:.3f}\n")
        
        if 'avg_steps_success' in summary:
            steps = summary['avg_steps_success']
            self.results_text.insert('end', f"Steps:   {steps['mean']:.2f} ± {steps['std']:.2f}\n")
        
        reward = summary['avg_reward']
        self.results_text.insert('end', f"Reward:  {reward['mean']:.2f} ± {reward['std']:.2f}\n")
    
    def generate_quick_comparison(self):
        """Generate quick comparison plot."""
        group = self.quick_group_var.get()
        if not group:
            messagebox.showwarning("Warning", "Select a scenario group!")
            return
        
        self._generate_comparison_plot(group, self.quick_metric_var.get(), self.quick_compare_frame)
    
    def generate_custom_comparison(self):
        """Generate custom comparison plot - ACTUALLY WORKS NOW!"""
        varying_params = [name for name, data in self.custom_params.items() if data['vary'].get()]
        
        if len(varying_params) == 0:
            messagebox.showerror("Error", "Please select one parameter to vary!")
            return
        elif len(varying_params) > 1:
            messagebox.showerror("Error", "Please select only ONE parameter to vary!")
            return
        
        varying_param = varying_params[0]
        varying_values = [val for val, var in self.custom_params[varying_param]['values'] if var.get()]
        
        if len(varying_values) < 2:
            messagebox.showerror("Error", f"Select at least 2 values for {varying_param}!")
            return
        
        # Get fixed parameters
        fixed_params = {}
        for param_name, param_data in self.custom_params.items():
            if param_name != varying_param:
                selected = [val for val, var in param_data['values'] if var.get()]
                if len(selected) != 1:
                    messagebox.showerror("Error", f"Select exactly ONE value for {param_name}!")
                    return
                fixed_params[param_name] = selected[0]
        
        # NOW ACTUALLY SEARCH FOR MATCHING EXPERIMENTS!
        base_dir = "results/experiments"
        
        # Search in both custom and default folders
        all_scenarios = []
        
        if os.path.exists(base_dir):
            for root, dirs, files in os.walk(base_dir):
                has_results = any(f.endswith("_config.json") for f in files)
                if has_results:
                    rel_path = os.path.relpath(root, base_dir)
                    all_scenarios.append(rel_path)
        
        if not all_scenarios:
            messagebox.showerror("Error", 
                            "No experiments found!\n\n"
                            "Run some experiments first in Tab 1.")
            return
        
        # Filter scenarios that match our parameters
        matching_scenarios = []
        
        for scenario_path in all_scenarios:
            # Load one result to check config
            full_path = os.path.join(base_dir, scenario_path)
            results = load_scenario_results(full_path)
            
            if not results:
                continue
            
            # Check if this scenario matches our fixed parameters
            config = results[0].config
            
            # Build match criteria
            matches = True
            varying_value = None
            
            # Check grid size
            if 'grid_size' != varying_param:
                if config['width'] != fixed_params['grid_size']:
                    matches = False
            else:
                varying_value = config['width']
            
            # Check hunters
            if 'hunters' != varying_param:
                if config['n_hunters'] != fixed_params['hunters']:
                    matches = False
            else:
                varying_value = config['n_hunters']
            
            # Check prey policy
            if 'prey_policy' != varying_param:
                if config['prey_policy'] != fixed_params['prey_policy']:
                    matches = False
            else:
                varying_value = config['prey_policy']
            
            # Check reward mode
            if 'reward_mode' != varying_param:
                if config['reward_mode'] != fixed_params['reward_mode']:
                    matches = False
            else:
                varying_value = config['reward_mode']
            
            # Check boundary
            if 'boundary' != varying_param:
                expected_torus = (fixed_params['boundary'] == 'torus')
                if config['torus'] != expected_torus:
                    matches = False
            else:
                varying_value = 'torus' if config['torus'] else 'walls'
            
            # Check state mode (if present in config)
            # Note: state_mode might not be in config for older experiments
            # We'll skip this check for now
            
            if matches and varying_value in varying_values:
                matching_scenarios.append((scenario_path, varying_value))
        
        if not matching_scenarios:
            # Build helpful error message
            fixed_str = ", ".join([f"{k}={v}" for k, v in fixed_params.items()])
            messagebox.showerror("No Matching Experiments", 
                            f"No experiments found matching:\n\n"
                            f"Varying: {varying_param}\n"
                            f"Fixed: {fixed_str}\n\n"
                            f"Run experiments with these parameters in Tab 1:\n"
                            f"1. Set parameters to match fixed values\n"
                            f"2. Run experiment for each value of {varying_param}\n"
                            f"3. Come back here to compare!")
            return
        
        # Check if we have at least 2 different values
        unique_values = set(v for _, v in matching_scenarios)
        if len(unique_values) < 2:
            messagebox.showerror("Error", 
                            f"Found experiments but only for: {unique_values}\n\n"
                            f"Need experiments for at least 2 values of {varying_param}")
            return
        
        # Group by varying value
        grouped = {}
        for scenario_path, value in matching_scenarios:
            if value not in grouped:
                grouped[value] = []
            grouped[value].append(scenario_path)
        
        # For comparison, we need to aggregate results for each varying value
        # Load and combine results
        comparison_data = {}
        
        for value, scenario_paths in grouped.items():
            # Combine all results for this value
            all_results = []
            for scenario_path in scenario_paths:
                full_path = os.path.join(base_dir, scenario_path)
                results = load_scenario_results(full_path)
                all_results.extend(results)
            
            if all_results:
                # Calculate stats
                from experiments.metrics import MultiRunStats
                stats = MultiRunStats(all_results)
                summary = stats.get_summary()
                
                # Use value as key
                comparison_data[str(value)] = summary
        
        if not comparison_data:
            messagebox.showerror("Error", "Failed to load comparison data!")
            return
        
        # NOW GENERATE THE PLOT!
        self._generate_custom_comparison_plot(
            comparison_data,
            self.custom_metric_var.get(),
            varying_param,
            fixed_params,
            self.custom_compare_frame
        )
    
    def _generate_custom_comparison_plot(self, comparison, metric, varying_param, fixed_params, frame):
        """Generate the actual custom comparison plot."""
        # Clear frame
        for widget in frame.winfo_children():
            widget.destroy()
        
        # Create plot
        fig = plt.Figure(figsize=(12, 7))
        ax = fig.add_subplot(111)
        
        scenario_names = list(comparison.keys())
        means = [comparison[s][metric]['mean'] for s in scenario_names]
        stds = [comparison[s][metric]['std'] for s in scenario_names]
        
        x = range(len(scenario_names))
        ax.bar(x, means, yerr=stds, capsize=5, color='#e74c3c', alpha=0.7, edgecolor='black', linewidth=1.5)
        
        ax.set_xticks(x)
        labels = [str(s).replace('_', ' ').title() for s in scenario_names]
        ax.set_xticklabels(labels, rotation=45, ha='right')
        
        metric_labels = {
            'success_rate': 'Success Rate',
            'avg_steps_success': 'Average Steps',
            'avg_reward': 'Average Reward'
        }
        ax.set_ylabel(metric_labels.get(metric, metric), fontsize=12, fontweight='bold')
        ax.set_title(f'Custom Comparison: {varying_param.replace("_", " ").title()}', 
                    fontsize=14, fontweight='bold', pad=20)
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add parameter box
        if fixed_params:
            param_text = "Fixed Parameters:\n" + "─" * 30 + "\n"
            for key, value in fixed_params.items():
                param_text += f"{key.replace('_', ' ').title()}: {value}\n"
            
            props = dict(boxstyle='round,pad=0.8', facecolor='lightgreen', alpha=0.8, 
                        edgecolor='black', linewidth=2)
            ax.text(0.98, 0.98, param_text.strip(), transform=ax.transAxes,
                    fontsize=10, verticalalignment='top', horizontalalignment='right',
                    bbox=props, family='monospace', fontweight='bold')
        
        # Add count info
        total_runs = sum(comparison[s]['n_runs'] for s in scenario_names)
        ax.text(0.02, 0.02, f"Total runs analyzed: {total_runs}", 
            transform=ax.transAxes, fontsize=9, style='italic')
        
        plt.tight_layout()
        
        # Display
        canvas = FigureCanvasTkAgg(fig, master=frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill='both', expand=True)
        
        messagebox.showinfo("Success", 
                        f"Custom comparison generated!\n\n"
                        f"Comparing {len(scenario_names)} values of {varying_param}\n"
                        f"Total runs: {total_runs}")
    
    def _generate_comparison_plot(self, group, metric, frame):
        """Generate comparison plot."""
        for widget in frame.winfo_children():
            widget.destroy()
        
        base_dir = "results/experiments"
        group_path = os.path.join(base_dir, group)
        
        if not os.path.exists(group_path):
            messagebox.showerror("Error", 
                               f"Scenario group not found: {group}\n\n"
                               f"Run 'Run All Default Experiments' first!")
            return
        
        scenarios = []
        for item in os.listdir(group_path):
            item_path = os.path.join(group_path, item)
            if os.path.isdir(item_path):
                scenarios.append(os.path.join(group, item))
        
        if not scenarios:
            messagebox.showerror("Error", "No scenarios in group!")
            return
        
        comparison = compare_scenarios(base_dir, scenarios)
        
        if not comparison:
            messagebox.showerror("Error", "Failed to load data!")
            return
        
        varying_param, fixed_params = get_scenario_params(group)
        
        fig = plt.Figure(figsize=(12, 7))
        ax = fig.add_subplot(111)
        
        scenario_names = list(comparison.keys())
        means = [comparison[s][metric]['mean'] for s in scenario_names]
        stds = [comparison[s][metric]['std'] for s in scenario_names]
        
        x = range(len(scenario_names))
        ax.bar(x, means, yerr=stds, capsize=5, color='#3498db', alpha=0.7, edgecolor='black', linewidth=1.5)
        
        ax.set_xticks(x)
        labels = [s.split('\\')[-1].replace('_', ' ').title() for s in scenario_names]
        ax.set_xticklabels(labels, rotation=45, ha='right')
        
        metric_labels = {
            'success_rate': 'Success Rate',
            'avg_steps_success': 'Average Steps',
            'avg_reward': 'Average Reward'
        }
        ax.set_ylabel(metric_labels.get(metric, metric), fontweight='bold')
        ax.set_title(f'{varying_param} Comparison', fontweight='bold', pad=20)
        ax.grid(True, alpha=0.3, axis='y')
        
        if fixed_params:
            param_text = "Fixed Parameters:\n" + "─" * 30 + "\n"
            for key, value in fixed_params.items():
                param_text += f"{key}: {value}\n"
            
            props = dict(boxstyle='round,pad=0.8', facecolor='wheat', alpha=0.8, edgecolor='black', linewidth=2)
            ax.text(0.98, 0.98, param_text.strip(), transform=ax.transAxes,
                    fontsize=9, verticalalignment='top', horizontalalignment='right',
                    bbox=props, family='monospace', fontweight='bold')
        
        canvas = FigureCanvasTkAgg(fig, master=frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill='both', expand=True)
    
    def show_about(self):
        """Show about dialog."""
        messagebox.showinfo("About", 
                          "Predator-Prey RL Experiment Tool\n\n"
                          "Interactive GUI for multi-agent Q-learning\n"
                          "experiments in predator-prey environments.\n\n"
                          "Features:\n"
                          "• Configurable experiments\n"
                          "• Run all default scenarios\n"
                          "• Live episode visualization\n"
                          "• Result analysis\n"
                          "• Scenario comparison\n\n"
                          "Version: Phase 6.1")


def main():
    """Launch the main GUI."""
    root = tk.Tk()
    
    style = ttk.Style()
    try:
        style.theme_use('clam')
    except:
        pass
    
    app = MainGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
