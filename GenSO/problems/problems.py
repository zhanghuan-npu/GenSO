class Probs():
    def __init__(self,paras):

        if not isinstance(paras.problem, str):
            self.prob = paras.problem
            print("- Prob local loaded ")
        elif paras.problem == "msic":
            from .msic.msic import MSIC
            self.prob = MSIC(paras.msic_horizon, paras.msic_alpha)
        elif paras.problem == "dc":
            from .dc import dc
            self.prob = dc.DCV2()
            print("- Prob " + paras.problem + " loaded ")
        else:
            raise ValueError(f"Unknown problem: {paras.problem}")


    def get_problem(self):

        return self.prob
