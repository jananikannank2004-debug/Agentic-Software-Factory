class TodoApp:
    def __init__(self):
        self.todos = []

    def add(self, task):
        self.todos.append(task)
        return "Task added"

    def list(self):
        return self.todos

    def complete(self, task_id):
        index = task_id - 1
        if 0 <= index < len(self.todos):
            self.todos[index] += " (Completed)"
            return "Task completed"
        return "Task not found"

    def delete(self, task_id):
        index = task_id - 1
        if 0 <= index < len(self.todos):
            self.todos.pop(index)
            return "Task deleted"
        return "Task not found"


def main():
    app = TodoApp()
    while True:
        print("\n1. Add  2. List  3. Complete  4. Delete  5. Exit")
        choice = input("Choose: ")

        if choice == "1":
            print(app.add(input("Enter task: ")))
        elif choice == "2":
            print(app.list())
        elif choice == "3":
            print(app.complete(int(input("Task number: "))))
        elif choice == "4":
            print(app.delete(int(input("Task number: "))))
        elif choice == "5":
            break
        else:
            print("Invalid choice")


if __name__ == "__main__":
    main()
