from scipy.optimize import minimize
import csv
from pathlib import Path

history = []

def motor_speed(speed, u, disturbance, dt=0.1, tau=1.0, gain=2000.0):
    return speed + (dt / tau) *(gain*u - speed - disturbance )

#固定初始速度求输入序列的对应输出速度序列
def predict(speed_now, controls, disturbance=0.0, dt=0.1, tau=1.0, gain=2000.0):
    predict_speed = speed_now
    predictions = []#写函数内

    for u in controls:
        predict_speed = motor_speed(predict_speed, u, disturbance, dt, tau, gain)
        predictions.append(predict_speed)

    return predictions

#输出速度序列与参考速度求追踪代价，输入序列中当前输入与上一输入求改变代价
def score(predictions, controls, reference=1000.0, u_previous=0.5, weight=0.1):
    previous_u = u_previous
    change_cost = 0.0
    tracking_cost = 0.0

    for u in controls:
        change_cost = change_cost + ((u - previous_u)/0.1)**2
        previous_u = u

    for speed in predictions:
        tracking_cost = tracking_cost + ((speed - reference)/100)**2

    total_cost = tracking_cost + weight*change_cost

    return {
        "tracking_cost": tracking_cost,
        "change_cost": change_cost,
        "total_cost": total_cost,
    }


def choose_control(
    speed_now, u_previous,
    reference=1000.0, weight=0.1, dt=0.1, disturbance_est=0.0, u_max=1.0
):
    def objective(controls):        
        predictions = predict(speed_now=speed_now, controls=controls, disturbance=disturbance_est, dt=dt)
        costs = score(predictions=predictions, controls=controls, reference=reference, u_previous=u_previous, weight=weight)

        return costs["total_cost"]

    result = minimize(
        objective,
        x0=[u_previous] * 10,#controls
        method="SLSQP",
        bounds=[(0.0, u_max)] * 10,
        options={"maxiter": 100, "ftol": 1e-9},
    )

    if not result.success:
        raise RuntimeError(result.message)

    return {
        "u": float(result.x[0]),
        "best_cost": float(result.fun),
        "success": bool(result.success),
    }

def simulate(load=200.0, use_estimate=True, u_max=1.0):
    speed = 900.0
    u_previous = 0.5
    reference = 1000.0
    weight = 0.1
    dt = 0.1
    tau = 1.0
    steps = 50
    disturbance_est = 0.0
    history = []

    # 放入仿真循环
    for step in range(steps):

        t_start = dt * step

        if t_start >= 1.0:
            disturbance_actual = load
        else:
            disturbance_actual = 0.0

        speed_before = speed
        disturbance_used = disturbance_est if use_estimate else 0.0

        decision = choose_control(
        speed_now=speed_before,
        u_previous=u_previous,
        reference=reference,
        weight=weight,
        dt=dt,
        disturbance_est=disturbance_used,
        u_max=u_max
        )

        u = decision["u"]#第一个

        # 用于反推负载
        speed_nominal = motor_speed(speed_before, u, disturbance=0.0, dt=dt)
        # 控制器本轮实际采用的模型预测
        speed_predicted = motor_speed(speed_before, u, disturbance=disturbance_used, dt=dt)
        # 实际对象
        speed = motor_speed(speed_before, u, disturbance=disturbance_actual, dt=dt)
        # 根据上面的公式计算新估计，仅供下一轮使用
        disturbance_est = tau/dt*(speed_nominal - speed)

        u_previous = u

        history.append({
        "time": (step + 1) * dt,
        "disturbance_actual": disturbance_actual,
        "disturbance_used": disturbance_used,  # 本轮使用的旧估计
        "disturbance_est": disturbance_est,    # 本轮结束得到的新估计
        "speed_before": speed_before,
        "u": u,
        "speed": speed,
        "speed_predicted": speed_predicted,
        "prediction_error": speed_predicted - speed,
        "tracking_error": reference - speed,
        "best_cost": decision["best_cost"],
        "success": decision["success"],
        })

    return history

def simulate_pi(load=200.0, u_max=1.0):
    speed = 900.0
    integral = 0.0
    reference = 1000.0
    tau = 1.0
    dt = 0.1
    steps = 50
    Kp = 0.002
    Ki = 0.001
    u_base = reference / 2000.0
    history = []
    u_min = 0
    anti_windup = True

    #PI仿真循环
    for step in range(steps):

        t_start = step * dt

        if t_start >= 1.0:
            disturbance_actual = load
        else:
            disturbance_actual = 0.0


        speed_before = speed
        error = reference - speed

        integral_candidate = integral + error * dt

        #PI核心公式
        u_candidate = u_base + Kp * error + Ki * integral_candidate

        #抗饱和
        push_upper = u_candidate > u_max and error > 0
        push_lower = u_candidate < u_min and error < 0

        freeze_integral = anti_windup and (push_upper or push_lower)

        if not freeze_integral :
            integral = integral_candidate

        u_raw = u_base + Kp * error + Ki * integral
        u = max(u_min,min(u_max,u_raw))
        speed = motor_speed(speed_before, u, disturbance_actual, dt = dt)

        history.append({
        "time": (step + 1) * dt,
        "speed_before":speed_before,
        "speed": speed,
        "u": u,
        "tracking_error": reference - speed,
        "disturbance_actual": disturbance_actual,
        "integral": integral,   
        })

    return history

def summarize(history, dt=0.1, reference=1000.0, u_initial=0.5):
    iae = 0.0#累计绝对误差
    overshoot = 0.0
    input_tv = 0.0
    previous_u = u_initial

    for row in history:
        # 累加绝对误差乘以 dt
        iae = iae + abs(reference - row["speed"])*dt

        # 更新最大超调，可使用 max()
        overshoot = max(overshoot, (row["speed"] - reference))

        # 累加输入变化的绝对值，再更新 previous_u
        input_tv = input_tv + abs(row["u"] - previous_u)
        previous_u = row["u"]

    return {
        "iae": iae,
        "overshoot": overshoot,
        "input_tv": input_tv,
        "final_error": reference - history[-1]["speed"],
    }


output_dir = Path(__file__).resolve().parent / "results"
output_dir.mkdir(exist_ok=True)

for u_max in (1.0, 0.55):
    history_pi = simulate_pi(load=200.0, u_max=u_max)
    history_mpc = simulate(
        load=200.0,
        use_estimate=True,
        u_max=u_max,
    )

    metrics_pi = summarize(history_pi)
    metrics_mpc = summarize(history_mpc)

    max_u_pi = max(row["u"] for row in history_pi)
    max_u_mpc = max(row["u"] for row in history_mpc)

    #允许浮点误差
    within_bounds_pi = all(
        -1e-8 <= row["u"] <= u_max + 1e-8
        for row in history_pi
    )
    within_bounds_mpc = all(
        -1e-8 <= row["u"] <= u_max + 1e-8
        for row in history_mpc
    )

    print(f"PI | u_max={u_max:.2f} | IAE={metrics_pi['iae']:.2f} rpm·s | "
          f"最大超调={metrics_pi['overshoot']:.2f} rpm | "
          f"输入TV={metrics_pi['input_tv']:.4f} | 输入满足边界={within_bounds_pi}")

    print(f"MPC | u_max={u_max:.2f} | IAE={metrics_mpc['iae']:.2f} rpm·s | "
          f"最大超调={metrics_mpc['overshoot']:.2f} rpm | "
          f"输入TV={metrics_mpc['input_tv']:.4f} | 输入满足边界={within_bounds_mpc}")

    path = output_dir / f"speed_{u_max:.2f}.csv"

    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["time_s", "PI_rpm", "MPC_rpm", "target_rpm"])
        writer.writerow([0.0, 900.0, 900.0, 1000.0])

        for pi_row, mpc_row in zip(history_pi, history_mpc):
            time_s = pi_row["time"]
            pi_speed = pi_row["speed"]
            mpc_speed = mpc_row["speed"]
            writer.writerow([time_s, pi_speed, mpc_speed, 1000.0])












