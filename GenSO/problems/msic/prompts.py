

FEATURE_INPUTS = ("t", "z", "d", "mu")
DEMAND_FEATURE_INPUTS = ("t", "d", "mu")


class BasisPrompts:
    def get_func_name(self):
        return "get_feature"

    def get_func_outputs(self):
        return ("feature",)

    def __init__(self, case, fit, *, demand_only=False):
        self.case = case
        self.demand_only = demand_only
        noise_paths = fit[:5]
        demand_paths = case.demands(noise_paths)
        if demand_only:
            self.examples = "\n".join(
                f"Path {i}: d={d.round(8).tolist()}"
                for i, d in enumerate(demand_paths, start=1)
            )
        else:
            self.examples = "\n".join(
                f"Path {i}: d={d.round(8).tolist()}, z={z.round(8).tolist()}"
                for i, (d, z) in enumerate(zip(demand_paths, noise_paths), start=1)
            )

    def get_problem_name(self):
        return "multiple-stage inventory control"

    def get_problem_description(self):
        if self.demand_only:
            history = (
                "In period t=0,...,T-1, H_t=(D_0,...,D_{t-1}) is the observed "
                "demand history. Order q_t in [0,260] before observing D_t. "
            )
            rule_inputs = "t,d_i[:t],mu"
            examples = "demand histories"
            example_heading = "Five fitting demand paths"
        else:
            history = (
                "The zero-mean innovations Z_t are independent across periods and "
                f"take values in [-{self.case.bound}, {self.case.bound}]. "
                "In period t=0,...,T-1, H_t=(Z_0,...,Z_{t-1},D_0,...,D_{t-1}) is the "
                "observed history. Order q_t in [0,260] before observing D_t and Z_t. "
            )
            rule_inputs = "t,z_i[:t],d_i[:t],mu"
            examples = "paired examples"
            example_heading = "Five paired fitting paths"
        return (
            f"A single product is managed for T={self.case.horizon} periods. "
            f"The nominal demand level is mu={self.case.mu}. Demand has an unknown "
            f"autoregressive structure. {history}"
            "Delivery is immediate, unmet demand carries forward, and X_t is the opening "
            "net inventory. The cost and inventory transition are\n"
            "X_0=0, X_{t+1}=X_t+q_t-D_t.\n"
            "C_t(q,x')=0.1*q+0.02*[x']^+ + b_t*[-x']^+, where [u]^+=max(u,0), "
            "b_t=0.4 before the last period and b_{T-1}=4.0.\n\n"
            "Dynamic program:\n"
            "V_T(x,H_T)=0.\n"
            "V_t(x,H_t)=min_{0<=q<=260} E[C_t(q,x+q-D_t)"
            "+V_{t+1}(x+q-D_t,H_{t+1}) | H_t].\n\n"
            "Policy: u_{it}=a_t+sum_k w_{tk} f_k(" + rule_inputs + ")-X_{it}. "
            "Execute q=clip(u,0,260) with actual opening inventory. "
            "Let R=u+X (desired pre-demand stock). The fitting LP uses opening inventory bounds L<=X<=H starting at L=H=0. "
            "For each path and period impose U>=max(0,R-L), L_next<=min(R,L+260)-D, H_next>=max(R,H)-D. "
            "Fit all free coefficients jointly by minimizing mean total upper cost over 50 paths, summing 0.1 U + 0.02 [H_next]^+ + b_t [-L_next]^+ across periods. Select by actual cost on 50 independent validation paths.\n"
            "Design an order adjustment feature. The rule already subtracts opening net inventory with fixed coefficient -1. Do not encode inventory again. "
            f"Infer demand dynamics using only the {examples} below. Return one scalar feature, zero at t=0. The intercept handles the initial period.\n"
            f"{example_heading}:\n{self.examples}"
        )

    def get_func_inputs(self):
        return DEMAND_FEATURE_INPUTS if self.demand_only else FEATURE_INPUTS

    def get_func_signature(self):
        if self.demand_only:
            return "def get_feature(t: int, d: np.ndarray, mu: float) -> float:"
        return "def get_feature(t: int, z: np.ndarray, d: np.ndarray, mu: float) -> float:"

    def get_inout_inf(self):
        if self.demand_only:
            return (
                "t is zero-based. d contains exactly the t demands observed before "
                "this order and is empty at t=0. mu is the nominal demand level. "
                "Return a finite scalar computed only from these inputs. "
                "NumPy (np) and math are available.\n"
            )
        return (
            "t is zero-based. z and d contain exactly the t paired innovations and demands "
            "observed before this order. Neither array includes the current or future period. "
            "mu is the nominal demand level. Return a finite scalar computed only from these "
            "inputs. At t=0, z and d are empty. NumPy (np) and math are available.\n"
        )

    def get_func_example(self):
        return (
            f"{self.get_func_signature()}\n"
            "    return float(d[-1] - mu) if t else 0.0\n"
        )
