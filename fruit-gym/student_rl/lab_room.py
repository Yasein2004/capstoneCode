from curve_plotter import CurvePlotter

plotter = CurvePlotter(
    runs={"DrM": r"C:\Users\ACER\Desktop\f_2\fruit-gym\student_rl\train.csv"
          },
    title="fruit_gym_agent",
    out_dir="plots",
)
##plotter.run()                  # dormant ratio + cumulative reward
plotter.run(show=True)         # also pops the figures up
plotter.run(combined=True)     # both metrics side by side in one figure