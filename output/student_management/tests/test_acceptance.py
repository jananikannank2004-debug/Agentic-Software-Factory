import pytest

from cli import add_student, view_student, update_student, delete_student, search_student


def test_add_student():
    student = Student(name='John Doe', age=20, grade='A')
    add_student(student)
    assert len(Student.all_students) == 1
    assert Student.all_students[0] == student

def test_view_student():
    student = Student(name='Jane Smith', age=22, grade='B')
    add_student(student)
    retrieved_student = view_student(student.id)
    assert retrieved_student == student

def test_update_student():
    student = Student(name='Alice Johnson', age=21, grade='C')
    add_student(student)
    student.age = 22
    update_student(student)
    retrieved_student = view_student(student.id)
    assert retrieved_student.age == 22

def test_delete_student():
    student = Student(name='Bob Brown', age=23, grade='D')
    add_student(student)
    delete_student(student.id)
    assert len(Student.all_students) == 0

def test_search_student():
    student = Student(name='Charlie Davis', age=24, grade='E')
    add_student(student)
    result = search_student('Charlie Davis')
    assert result == [student]
