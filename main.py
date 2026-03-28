
from dataset_capture import capture_dataset
from train_model import train_model
from recognize import recognize_and_mark

def menu():
    print("\nSMART ATTENDANCE SYSTEM")
    print("1. Capture Dataset")
    print("2. Train Model")
    print("3. Recognize & Mark Attendance")
    print("4. Exit")

while True:
    menu()
    ch = input("Enter choice: ")
    if ch == "1":
        name = input("Enter person name: ")
        uid = input("Enter numeric ID (e.g., 1,2,3): ")
        capture_dataset(name, uid)
    elif ch == "2":
        train_model()
    elif ch == "3":
        recognize_and_mark()
    elif ch == "4":
        break
    else:
        print("Invalid choice")
