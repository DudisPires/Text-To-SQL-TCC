PRAGMA foreign_keys = ON;

-- ======================
-- TABELA: ALUNO
-- ======================
INSERT INTO aluno (id, nome, email, data_nascimento, idade) VALUES
(1, 'Ana Souza', 'ana@academia.com', '1998-04-12'),
(2, 'Bruno Lima', 'bruno@academia.com', '1995-09-30'),
(3, 'Carla Mendes', 'carla@academia.com', '2001-01-18');

-- ======================
-- TABELA: PLANO
-- ======================
INSERT INTO plano (id, nome, valor_mensal) VALUES
(1, 'Mensal', 120.00),
(2, 'Trimestral', 300.00);

-- ======================
-- TABELA: TREINADOR
-- ======================
INSERT INTO treinador (id, nome, especialidade) VALUES
(1, 'Carlos Silva', 'Musculação'),
(2, 'Fernanda Rocha', 'Funcional');

-- ======================
-- TABELA: MATRICULA
-- ======================
INSERT INTO matricula (id, aluno_id, plano_id, data_inicio) VALUES
(1, 1, 1, '2024-01-10'),
(2, 2, 2, '2024-02-01'),
(3, 3, 1, '2024-03-15');

-- ======================
-- TABELA: TREINO
-- ======================
INSERT INTO treino (id, aluno_id, treinador_id, tipo) VALUES
(1, 1, 1, 'Musculação'),
(2, 2, 2, 'Funcional'),
(3, 3, 1, 'Musculação');
