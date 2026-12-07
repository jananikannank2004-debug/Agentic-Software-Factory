from cli import add_student, view_students, update_student, delete_student, search_student


def test_view_students():
    students = [{'id': 1, 'name': 'Alice'}, {'id': 2, 'name': 'Bob'}]
    result = view_students()
    assert len(result) == 2


def test_view_student():
    student = {'id': 1, 'name': 'Alice'}
    retrieved_student = view_students(student['id'])
    assert retrieved_student['name'] == 'Alice'


def test_add_student():
    student = {'id': 3, 'name': 'Charlie'}
    add_student(student)
    assert view_students(student['id']) == student


def test_delete_student():
    student = {'id': 1, 'name': 'Alice'}
    delete_student(student['id'])
    assert view_students(student['id']) is None


def test_update_student():
    student = {'id': 2, 'name': 'Bob'}
    update_student(student['id'], {'name': 'Robert'})
    assert view_students(student['id'])['name'] == 'Robert'