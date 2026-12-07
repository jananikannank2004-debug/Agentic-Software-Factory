def add_student(student_id, name):  # Add function implementation here
    students = load_students()
    if students:
        for student in students:
            print(f"Name: {student.name}, Age: {student.age}")
    else:
        print("No students found.")
def view_students():
    students = load_students()
    if students:
        return students
    else:
        return []
    students = load_students()
    if students:
        return students[0]
    else:
        return None
    students = load_students()
    if students:
        return [student for student in students]
    else:
        return []  # Add function implementation here
    students = load_students()
    if students:
        return [student for student in students]
    else:
        return []
def update_student(student_id, age):  # Add function implementation here
    students = load_students()
    if students:
        for student in students:
            if student.student_id == student_id:
                student.age = age
                break
    save_students(students)
def delete_student(student_id):  # Add function implementation here
    students = load_students()
    if students:
        students = [student for student in students if student.student_id != student_id]
        save_students(students)
def search_student(name):  # Add function implementation here
    students = load_students()
    if students:
        return [student for student in students if student.name == name]
    else:
        return []
    students = load_students()
    if students:
        for student in students:
            print(f"Name: {student.name}, Age: {student.age}")
    else:
        print("No students found.")