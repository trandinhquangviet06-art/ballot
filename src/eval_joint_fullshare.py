"""Standalone evaluation: pass --checkpoint PATH, optionally --splits train val test."""
import multiprocessing
from joint_fullshare.evaluate import main


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
