#!/usr/bin/env python

import unittest
from cli import TodoApp


class TestTodoApp(unittest.TestCase):
    def setUp(self):
        self.app = TodoApp()

    def test_add(self):
        self.app.add('Buy milk')
        self.assertEqual(self.app.todos, ['Buy milk'])

    def test_list(self):
        self.app.add('Buy milk')
        self.app.add('Buy bread')
        self.app.list()

    def test_complete(self):
        self.app.add('Buy milk')
        self.app.complete(1)
        self.assertEqual(self.app.todos, ['Buy milk (Completed)'])

    def test_delete(self):
        self.app.add('Buy milk')
        self.app.delete(1)
        self.assertEqual(self.app.todos, [])

if __name__ == '__main__':
    unittest.main()
