-- Remover tabelas antigas (caso existam)
DROP TABLE IF EXISTS enrollments;
DROP TABLE IF EXISTS students;
DROP TABLE IF EXISTS courses;

-- Tabela de estudantes
CREATE TABLE students (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    age INTEGER
);

-- Tabela de cursos
CREATE TABLE courses (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL
);

-- Tabela de matrículas (relacionamento)
CREATE TABLE enrollments (
    id INTEGER PRIMARY KEY,
    student_id INTEGER,
    course_id INTEGER,
    grade REAL,
    FOREIGN KEY (student_id) REFERENCES students(id),
    FOREIGN KEY (course_id) REFERENCES courses(id)
);

-- Inserindo estudantes
INSERT INTO students (id, name, age) VALUES
(1, 'Ana Souza', 25),
(2, 'Bruno Lima', 30),
(3, 'Carla Mendes', 22),
(4, 'Diego Alves', 28);

-- Inserindo cursos
INSERT INTO courses (id, name) VALUES
(1, 'Musculação'),
(2, 'Crossfit'),
(3, 'Natação');

-- Inserindo matrículas com notas
INSERT INTO enrollments (id, student_id, course_id, grade) VALUES
-- Ana (tem média alta em vários cursos)
(1, 1, 1, 9.0),
(2, 1, 2, 8.5),

-- Bruno (não atende critério)
(3, 2, 1, 7.0),
(4, 2, 2, 6.5),

-- Carla (tem média alta em mais de um curso)
(5, 3, 1, 9.5),
(6, 3, 2, 9.0),
(7, 3, 3, 8.5),

-- Diego (só um curso com média alta)
(8, 4, 3, 9.2);