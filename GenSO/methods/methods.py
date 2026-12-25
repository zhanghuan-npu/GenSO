class Methods():
    def __init__(self,paras,problem) -> None:
        self.paras = paras      
        self.problem = problem

    def get_method(self):
        if self.paras.method == "lpbs_v2":
            from .LPBS_v2.lpbs import LPBS
            return LPBS(self.paras, self.problem)
        raise ValueError(f"Unknown method: {self.paras.method}")
