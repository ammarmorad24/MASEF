import ast
try:
    with open(r'd:\Documents\FCAI\Grad Project\demos\MASEF\traces\MASEFV2\MASEF\layers\agents\metrics\td_credit.py', 'r') as f:
        ast.parse(f.read())
    print('Syntax OK')
except SyntaxError as e:
    print(f'Syntax Error: {e}')
    exit(1)
except FileNotFoundError as e:
    print(f'File Not Found: {e}')
    exit(1)
