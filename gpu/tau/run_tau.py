"""Same as chronos_follow.py, but predicts 7 quantile levels (0.5..0.99) for the tau figure."""
import chronos_ft2 as F
F.QL = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
import chronos_follow
if __name__ == "__main__":
    chronos_follow.main()
