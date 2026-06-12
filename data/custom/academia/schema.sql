CREATE TABLE aluno (
    id INTEGER PRIMARY KEY,
    nome TEXT NOT NULL,
    email TEXT UNIQUE,
    data_nascimento DATE,
    idade INTEGER
);

CREATE TABLE plano (
    id INTEGER PRIMARY KEY,
    nome TEXT NOT NULL,
    valor_mensal REAL
);

CREATE TABLE treinador (
    id INTEGER PRIMARY KEY,
    nome TEXT NOT NULL,
    especialidade TEXT
);

CREATE TABLE matricula (
    id INTEGER PRIMARY KEY,
    aluno_id INTEGER,
    plano_id INTEGER,
    data_inicio DATE,
    FOREIGN KEY (aluno_id) REFERENCES aluno(id),
    FOREIGN KEY (plano_id) REFERENCES plano(id)
);

CREATE TABLE treino (
    id INTEGER PRIMARY KEY,
    aluno_id INTEGER,
    treinador_id INTEGER,
    tipo TEXT,
    FOREIGN KEY (aluno_id) REFERENCES aluno(id),
    FOREIGN KEY (treinador_id) REFERENCES treinador(id)
);
