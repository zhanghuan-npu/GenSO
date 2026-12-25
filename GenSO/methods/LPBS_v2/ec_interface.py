import ast
import random
import warnings


class InterfaceEC:
    tournament_size = 3
    max_h = 10

    def __init__(self, pop_size, llm_interface, debug_mode, interface_prob):
        self.pop_size = pop_size
        self.interface_eval = interface_prob
        self.llm = llm_interface
        self.debug = debug_mode

        if not self.debug:
            warnings.filterwarnings("ignore")

    def seq_init_population(self, pop_size, seeds=()):
        population = list(seeds)

        while len(population) < pop_size:
            if population:
                individual = self.llm.next_individual_of(population)
            else:
                individual = self.llm.new_individual()
            if individual is None:
                continue
            individual = self.pilot_run_and_repair(individual)
            if individual is not None:
                population.append(individual)
                print(len(population))

        return population

    def pilot_run_and_repair(self, individual):
        for _ in range(2):
            if self.interface_eval.pilot_run(individual).basis_error_index is None:
                return individual
            individual = self.llm.repair(individual)
            if individual is None:
                return None
        if self.interface_eval.pilot_run(individual).basis_error_index is None:
            return individual
        return None

    def evaluate_population(self, population):
        return [self.interface_eval.evaluate_ind(individual) for individual in population]

    @staticmethod
    def _fitness_key(individual):
        return individual.fitness

    def tournament_selection(self, population, size=None):
        size = self.tournament_size if size is None else size
        competitor_count = min(size, len(population))
        competitors = random.sample(population, competitor_count)
        return min(competitors, key=self._fitness_key)

    @staticmethod
    def _basis_key(code):
        try:
            return ast.dump(ast.parse(code), include_attributes=False)
        except (SyntaxError, TypeError):
            return " ".join(str(code).split())

    @classmethod
    def _basis_keys(cls, individual):
        return {
            cls._basis_key(code)
            for code in individual.basis_codes[:individual.H]
        }

    @staticmethod
    def basis_coefficient_scores(individual):
        if hasattr(individual, "basis_scores"):
            return individual.basis_scores
        return [
            sum(abs(row[index + 1]) for row in individual.y_coef)
            for index in range(individual.H)
        ]

    @classmethod
    def mutation_basis_index(cls, individual):
        """Choose the least-used basis deterministically, breaking ties by index."""
        scores = cls.basis_coefficient_scores(individual)
        return min(range(individual.H), key=lambda index: (scores[index], index))

    def mutation_population(self, population, count):
        offspring = []
        while len(offspring) < count:
            parent = self.tournament_selection(population)
            basis_index = self.mutation_basis_index(parent)
            child = self.llm.mutate_individual(parent, basis_index)
            if child is None:
                continue
            child = self.pilot_run_and_repair(child)
            if child is None:
                continue
            child = self.interface_eval.evaluate_ind(child)
            offspring.append(child)
        return offspring

    def _select_concat_parents(self, population):
        desired_parent_count = random.randint(2, 5)
        available = list(population)
        parents = []
        seen_basis = set()

        while available and len(parents) < desired_parent_count:
            remaining_h = self.max_h - len(seen_basis)
            if remaining_h <= 0:
                break

            viable = []
            for candidate in available:
                novel_basis = self._basis_keys(candidate) - seen_basis
                if 0 < len(novel_basis) <= remaining_h:
                    viable.append(candidate)
            if not viable:
                break

            parent = self.tournament_selection(viable)
            parents.append(parent)
            seen_basis.update(self._basis_keys(parent))
            available = [candidate for candidate in available if candidate is not parent]

        return parents

    def concat_population(self, population, count):
        offspring = []
        while len(offspring) < count:
            parents = self._select_concat_parents(population)
            child = self.llm.concat_individuals(parents, max_h=self.max_h)
            child = self.interface_eval.evaluate_ind(child)
            offspring.append(child)
        return offspring

    def crossover_population(self, population, count):
        offspring = []
        while len(offspring) < count:
            parent_a = self.tournament_selection(population)
            second_parent_pool = [
                individual for individual in population
                if individual is not parent_a
            ]
            parent_b = self.tournament_selection(
                second_parent_pool if second_parent_pool else population
            )
            children = self.llm.crossover_individuals(parent_a, parent_b)
            for child in children:
                child = self.interface_eval.evaluate_ind(child)
                offspring.append(child)
                if len(offspring) == count:
                    break
        return offspring

    def regenerate_population(self, population, count):
        offspring = []
        while len(offspring) < count:
            child = self.llm.next_individual_of(population + offspring)
            if child is None:
                continue
            child = self.pilot_run_and_repair(child)
            if child is None:
                continue
            child = self.interface_eval.evaluate_ind(child)
            offspring.append(child)
        return offspring

    def manage_population(self, parents, offspring):
        """Keep the pop_size individuals with the lowest fitness."""
        combined = list(parents) + list(offspring)
        return sorted(combined, key=self._fitness_key)[:self.pop_size]

    @classmethod
    def get_best_individual(cls, population):
        return min(population, key=cls._fitness_key)
