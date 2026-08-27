# Object Oriented Programming System
"""
Class - Blue Print to creating objects
Object - The actual object of that class
"""

# Creation of Class and Object
class Car :
    color = "Blue"
    brand = "BMW"

car1 = Car()
car2 = Car()

print(car1.color)
print(car2.brand)

"""
__init__() function is invoked whenever an object is being created
which always take self paramter ( self is pointed to object being created)
Class is collection of attributes and methods
Attributes - data inside the Class
    Class attributes - all objects same
    Instance attributes - diff for object
    obj attr > class attr
Methods - Functions inside a class
if self is not taken as parameter they are called static methods
"""

# Creation of Class and Object
class Student :
    school = "GMS"
    def __init__(self, fullname, subject):
        self.name = fullname
        self.major = subject
        print(self)
        print("Creating new student record")
    @staticmethod    
    def hello():
        print("Hello")   
    def welcome(self):
        print("Welcome back to school",self.name)
    def get_major(self):
        return self.major

s1 = Student("Sidhartha","Mech")
print(s1.school)
print(s1.name)
print(s1.major)
s1.welcome()
s1.get_major()
s1.hello()

s2 = Student("Meghana","ECE")
print(s2.school)
print(s2.name)
print(s2.major)
s2.welcome()
print(s2.get_major())


# Practice 
"""
Create a student class that takes name and marks of 3 subjects as arguments in constructors, then create a method to print average
"""
import statistics

class StudentMarks :
    def __init__(self,name,maths,science,english):
        self.name = name
        self.maths_marks = maths
        self.science_marks = science
        self.english_marks = english
    def avg_marks(self):
        marks = [self.maths_marks, self.science_marks, self.english_marks ]
        average = statistics.mean(marks)
        return average

s1 = StudentMarks("Sidhartha",35,40,45)     
print(f"Average Marks of {s1.name} is {s1.avg_marks()}")   

"""
Abstraction - Hiding implementation details showing only  useful
Encapsulation - Wrapping Data and functions to single unit
Inheritance - 
Polymorphism - 
"""

# abstraction

class AbstractionCar:
    def __init__(self):
        self.acc = False,
        self.brk = False,
        self.clutch = False
    def start(self):
        self.clutch = True
        self.acc = True    
        print("Car is started")

i20 = AbstractionCar()
i20.start()

# encapsulation 

class BankAccount:
    def __init__(self,account,balance):
        self.account_number = account
        self.balance = balance
    def debit(self,amount):
        self.balance -= amount
        print("Rs", amount,"is debited", "your current balance is",self.get_balance())
    def credit(self,amount):
        self.balance += amount
        print("Rs", amount,"is credited", "your current balance is",self.get_balance())
    def get_balance(self):
        return self.balance

b1 = BankAccount("XYZ12345", 100000)
print(b1.account_number)  
print(b1.balance)  
b1.debit(10000)
b1.credit(20000)

