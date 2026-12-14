import torch

#L=(wx+a)^2
x=torch.tensor(2.0,requires_grad=True)
w=torch.tensor(3.0,requires_grad=True)

a=w*x
z=a+x
L=z**2

L.backward()

print(x.grad)
print(w.grad)

#L=(wx+b-y)^2
#x=2,w=3,b=1,y=5
x=torch.tensor(2.0)
w=torch.tensor(3.0,requires_grad=True)
b=torch.tensor(1.0,requires_grad=True)
y=torch.tensor(5.0)

a=w*x
y_hat=a+b
e=y_hat-y
L=e**2

L.backward()
print(f"w.grad: {w.grad}")
print(f"b.grad: {b.grad}")

#learning rate
alpha=0.1


with torch.no_grad():    #这里我们是在直接修改参数，所以不希望自动更新梯度
    w-=alpha*w.grad      #with：上下文管理器。with 某种环境设置： 执行代码。
    b-=alpha*b.grad

print(f"Updated w: {w.item()}") 
print(f"Updated b: {b}")

#使用更新后的参数重新进行前向传播
a=w*x
y_hat=a+b
e=y_hat-y
L=e**2

print(f"Updated Loss: {L.item()}")

#.item：将只包含单元素的Tensor转化为Python原生数值类型，例如float或int
print(f"tyep of w: {type(w)}")
print(f"tyep of w.item(): {type(w.item())}")

theta = 5.0
lr = 0.1

loss1 = (theta - 3) ** 2
grad = 2 * (theta - 3)

theta = theta - lr * grad
loss2 = (theta - 3) ** 2