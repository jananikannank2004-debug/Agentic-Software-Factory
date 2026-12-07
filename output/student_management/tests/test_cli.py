# Student Management Unit Tests

import pytest
from cli import add_student, view_students, update_student, delete_student, search_student

@pytest.fixture
def students():
    return {
        'Alice': {'age': 20},
        'Bob': {'age': 22}
    }

def test_add_student(monkeypatch):
    monkeypatch.setattr('sys.argv', ['cli.py', '1', 'Charlie', '23'])
    monkeypatch.setattr('builtins.input', lambda _: 'Charlie')
    add_student()
    assert 'Charlie' in students()

def test_view_students(monkeypatch):
    monkeypatch.setattr('sys.argv', ['cli.py', '2'])
    monkeypatch.setattr('builtins.input', lambda _: '')
    captured = view_students()
    assert 'Charlie' in captured

def test_update_student(monkeypatch):
    monkeypatch.setattr('sys.argv', ['cli.py', '3', 'Alice', '24'])
    monkeypatch.setattr('builtins.input', lambda _: 'Alice')
    update_student()
    assert students()['Alice']['age'] == 24

def test_delete_student(monkeypatch):
    monkeypatch.setattr('sys.argv', ['cli.py', '4', 'Alice'])
    monkeypatch.setattr('builtins.input', lambda _: 'Alice')
    delete_student()
    assert 'Alice' not in students()

def test_search_student(monkeypatch):
    monkeypatch.setattr('sys.argv', ['cli.py', '5', 'Charlie'])
    monkeypatch.setattr('builtins.input', lambda _: 'Charlie')
    captured = search_student()
    assert 'Charlie' in captured
