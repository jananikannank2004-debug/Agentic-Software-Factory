# Student Management Models

class Student:
    def __init__(self, name, age):
        self.name = name
        self.age = age



def load_students():
    try:
        with open('students.json', 'r') as file:
            return [Student(**student) for student in json.load(file)]
    except FileNotFoundError:
        return []


def save_students(students):
    with open('students.json', 'w') as file:
        json.dump([{'name': student.name, 'age': student.age} for student in students], file, indent=4)
