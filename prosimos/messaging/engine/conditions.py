"""Whether a message meets a consume entry's condition."""
from prosimos.branch_condition_rules import BranchConditionRule


class Conditions:
    """Conditions and their terms, for a waiting case or a future one."""

    def _condition_holds(self, condition, values, p_case):
        if condition is None:
            return True
        return any(all(self._term_holds(term, values, p_case) for term in alternative) for alternative in condition)

    def _term_holds(self, term, values, p_case):
        if term.attribute not in values:
            return False
        if term.case_attribute is None:
            compared_with = term.value
        elif term.case_attribute == "object_id":
            compared_with = self.object_id(p_case)
        else:
            case_values = self.sim_setup.bpmn_graph.get_all_attributes(p_case)
            if term.case_attribute not in case_values:
                return False
            compared_with = case_values[term.case_attribute]
            if term.comparison == "=" and term.case_attribute in self.object_type_names:
                message_value = values[term.attribute]
                if term.case_attribute in self.single_type_names:
                    return compared_with is not None and message_value == compared_with
                message_ids = message_value if isinstance(message_value, (list, tuple)) else (message_value,)
                return any(object_id in compared_with for object_id in message_ids)
        # the same comparison as branch rules
        return BranchConditionRule(term.attribute, term.comparison, compared_with).is_rule_true(
            {term.attribute: values[term.attribute]})

    def _only_creators_can_match(self, term, values):
        """A locally created id stays with its creator unless another case can receive or pick it."""
        name = term.case_attribute
        if term.comparison != "=" or name not in self.object_type_names:
            return False
        if any(name in point.objects for point in self.sim_setup.messaging.consume):
            return False
        if any(name == catalogue for _, catalogue, _ in self._reference_picks):
            return False

        value = values.get(term.attribute)
        if isinstance(value, (list, tuple)):
            if not value or name in self.single_type_names:
                return False
            ids = value
        else:
            ids = (value,)
        created = {join.id for join in self.object_joins if join.how == "created" and join.object_type == name}
        return all(isinstance(object_id, str) and object_id in created for object_id in ids)

    def _could_match(self, condition, values):
        """Whether an unfinished case, or one a start message may still create, could accept the message.
        Fixed values, case ids and objects exclusive to their creators can be decided now."""
        unfinished = self._unfinished
        future_cases = self.sim_setup.messaging.started_by_messages
        if condition is None:
            return bool(unfinished) or future_cases
        for alternative in condition:
            decided = [term for term in alternative if term.case_attribute in (None, "object_id")
                       or self._only_creators_can_match(term, values)]
            if any(all(self._term_holds(term, values, p_case) for term in decided) for p_case in unfinished):
                return True
            if future_cases and all(self._term_could_hold_for_a_future_case(term, values) for term in decided):
                return True
        return False

    def _term_could_hold_for_a_future_case(self, term, values):
        """For a case a start message may still create: '=' on object_id holds only for an id numbered at least
        the cases so far; any other comparison might hold."""
        if term.case_attribute is None:
            return self._term_holds(term, values, None)
        if term.case_attribute in self.object_type_names:
            return False  # every possible creator already exists
        if term.attribute not in values:
            return False
        if term.comparison != "=":
            return True
        prefix, _, number = str(values[term.attribute]).rpartition("-")
        return (prefix == self.id_prefix and number.isdigit() and str(int(number)) == number
                and int(number) >= len(self.log_info.trace_list))
