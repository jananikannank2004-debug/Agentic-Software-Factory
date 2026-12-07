def main():
    from todo.models import Todo
    todos = Todo.get_all()
    for todo in todos:
        print(todo)
    from todo.models import Todo
    todos = Todo.get_all()
    for todo in todos:
        print(todo)
