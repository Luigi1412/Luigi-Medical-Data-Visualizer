import medical_data_visualizer
import matplotlib.pyplot as plt

# Test the functions
if __name__ == "__main__":
    # Test cat plot
    cat_fig = medical_data_visualizer.draw_cat_plot()
    print("Cat plot created successfully!")
    
    # Test heat map
    heat_fig = medical_data_visualizer.draw_heat_map()
    print("Heat map created successfully!")
    
    # Show plots
    plt.show()
