"""Run this file from VS Code; training starts only under __main__."""
import multiprocessing
from joint_fullshare.train import main


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
