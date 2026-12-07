class Student:
    def __init__(self, name, age, grade=None):
        self.name = name
        self.age = age
        self.grade = grade

    def __str__(self):
        return f'Student(name={self.name}, age={self.age}, grade={self.grade})'