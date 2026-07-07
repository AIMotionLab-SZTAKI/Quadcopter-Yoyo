class Controller:
    def __init__(self, x0_val, N, params):
        """
        Generic MPC controller base class.
        This class defines common properties and the interface for
        all derived controllers (e.g., CasadiController, AcadosController).
        """

        # --- Initialization ---
        self.x0_val = x0_val      # Initial state vector
        self.N = N                # Prediction horizon
        self.params = params

        # --- Parameters (loaded from dictionary) ---
        self.dt_min = params["dt_min"]        # Minimum timestep for MPC
        self.dt_max = params["dt_max"]        # Maximum timestep for MPC
        self.U_min  = params["U_min"]         # Minimum vertical acceleration
        self.U_max  = params["U_max"]         # Maximum vertical acceleration
        self.h_min  = params["h_min"]         # Minimum allowed drone height
        self.h_max  = params["h_max"]         # Maximum allowed drone height
        self.x_target = params["x_target"]    # Target state for MPC
        self.alpha=params["alpha"]
        self.beta = params["beta"]            # Restitution coefficient
        self.r0 = params["r0"]                # Spiral base radius
        self.m=params["m"]
        self.J=params["J"]
        # Storage for MPC results
        self.u_opt = []                       # Optimal control sequence
        self.x_opt = []                       # Optimal state trajectory

   
    def solve(self):
        """
        Solve the control problem for the current time step.
        Must be implemented by the subclass (Casadi or Acados specific).
        """
        raise NotImplementedError("The solve() method must be implemented in the subclass.")
    def build_ocp(self):
        """
        Build am optimal control problem based of the used tools (CasAdi or Acados)
        """
        raise NotImplementedError("The build_ocp() method must be implemented in the subclass.")


    def control_loop(self):
        """
        Execute the MPC control loop over time.
        This method should handle the repeated solving and system updates.
        Must be implemented by the subclass.
        """
        raise NotImplementedError("The control_loop() method must be implemented in the subclass.")
    def initalize_x0(self,x0_val):
        """
        Initialize the first state
        """
        raise NotImplementedError("The Initialize_x0() method must be implemented in the subclass.")
    
    
