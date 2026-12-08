def splice(sequence, pair, token, key=lambda value: value, combine=lambda left, right, token: token):
    index = 0
    output = []
    while index < len(sequence):
        left = sequence[index]
        if index + 1 < len(sequence) and (key(left), key(sequence[index + 1])) == pair:
            output.append(combine(left, sequence[index + 1], token))
            index += 2
        else:
            output.append(left)
            index += 1
    return tuple(output)
