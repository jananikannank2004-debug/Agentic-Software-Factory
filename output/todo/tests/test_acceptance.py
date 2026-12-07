import pytest

from cli import TodoApp


def test_add_task():
    app = TodoApp()
    app.add_task('Buy groceries')
    tasks = app.list_tasks()
    assert 'Buy groceries' in tasks


def test_list_tasks():
    app = TodoApp()
    app.add_task('Buy groceries')
    tasks = app.list_tasks()
    assert 'Buy groceries' in tasks


def test_complete_task():
    app = TodoApp()
    app.add_task('Buy groceries')
    app.complete_task(1)
    tasks = app.list_tasks()
    assert 'Buy groceries' not in tasks


def test_delete_task():
    app = TodoApp()
    app.add_task('Buy groceries')
    app.delete_task(1)
    tasks = app.list_tasks()
    assert 'Buy groceries' not in tasks