
import os
import time

from svm import run_svm
from regression import run_regression

def clear_screen():
    os.system("cls" if os.name == "nt" else "clear")

def display_menu():
    clear_screen()
    print("=" * 55)
    print("       HEART DISEASE - MACHINE LEARNING")
    print("=" * 55)
    print("""
    [1] Support Vector Machine (SVM)
    [2] Linear Regression
    [3] Run both algorithms
    [4] About the project
    [0] Exit
    """)

    print("=" * 55)

def run_algorithm(name, function):
    print(f"\nLaunching {name}...")
    time.sleep(1)
    try:
        function()
        print(f"\n{name} completed successfully!")
    except Exception as error:
        print(f"\nError while running {name}: {error}")
    input("\nPress Enter to return to the menu...")

def about():
    clear_screen()

    print("=" * 55)
    print("                 ABOUT PROJECT")
    print("=" * 55)

    print("""
    Project: Heart Disease Dataset Analysis

    Algorithms:

    1. SVM:
       - Linear Kernel
       - Polynomial Kernel
       - RBF Kernel
    2. Linear Regression:
       - Predict maximum heart rate (thalach)
       - Based on age
    Dataset: heart.csv
    Language: Python
    """)
    input("\nPress Enter to return...")

def main():
    while True:
        display_menu()
        choice = input("Choose an option: ").strip()
        if choice == "1":
            run_algorithm("SVM", run_svm)
        elif choice == "2":
            run_algorithm(
                "Linear Regression",
                run_regression
            )
        elif choice == "3":
            run_algorithm("SVM", run_svm)
            run_algorithm(
                "Linear Regression",
                run_regression
            )
        elif choice == "4":
            about()
        elif choice == "0":

            print("\nThank you for using the program!")
            time.sleep(1)
            break
        else:
            print("\nInvalid choice!")
            time.sleep(1)

if __name__ == "__main__":
    main()
