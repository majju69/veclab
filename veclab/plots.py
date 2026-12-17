import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from veclab.config import FIGS

def save(fig,name):
    FIGS.mkdir(parents=True,exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGS/name,dpi=130)
    plt.close(fig)
    print(f"saved docs/figs/{name}")