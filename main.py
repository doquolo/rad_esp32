#!/usr/bin/env python3

import tkinter as tk

from dashboard import RobotDashboard


def main() -> None:
    root = tk.Tk()
    RobotDashboard(root)
    root.mainloop()


if __name__ == "__main__":
    main()
