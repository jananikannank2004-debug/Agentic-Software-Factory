# Todo Command-Line Application

## Overview
This is a simple command-line application to manage your todo list with features to add, list, complete, and delete tasks.

## Features
- **Add Task**: Adds a new task to the list.
- **List Tasks**: Displays all tasks in the list.
- **Complete Task**: Marks a task as completed.
- **Delete Task**: Removes a task from the list.

## Installation
1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/todo.git
   cd todo
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage
1. **Add a Task**
   ```bash
   todo add "Buy groceries"
   ```
2. **List Tasks**
   ```bash
   todo list
   ```
3. **Complete a Task**
   ```bash
   todo complete 1
   ```
4. **Delete a Task**
   ```bash
   todo delete 1
   ```

## Testing
To run the tests, execute:
```bash
pytest
```