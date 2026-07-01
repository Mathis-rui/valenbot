#!/usr/bin/env python3
"""第 3 步：人脸视觉伺服控制器。

把"人脸在眼内画面的偏移(offset)"当误差，每帧驱动眼球往减小误差的方向转一点，
闭环把脸调到画面正中（=眼球看着人）。输出 (theta 上下, psi 左右) 视线角，喂给 eye_gaze。
"""


class FaceTracker:
    def __init__(
        self,
        gain=8.0,            # 增益：每单位 offset 转多少度。大=快但易抖，小=稳但慢
        sign_lr=+1.0,        # 左右方向符号（闭环关键，实测定；水平已确认画面=真实，先 +1）
        sign_ud=+1.0,        # 上下方向符号（实测定）
        max_angle=8.5,       # 眼球可达范围 ±度（来自标定）
        deadzone=0.03,       # 死区：脸离中心这么近就不动，防抖
        smooth=0.5,          # 平滑：新角度和旧角度混合，越大越跟手、越小越稳
        recenter_decay=0.94,  # 没检测到脸时，眼球每帧往中心收回的比例
    ):
        self.gain = gain
        self.sign_lr = sign_lr
        self.sign_ud = sign_ud
        self.max_angle = max_angle
        self.deadzone = deadzone
        self.smooth = smooth
        self.recenter_decay = recenter_decay
        self.psi = 0.0    # 当前眼球左右角(度)，+=右
        self.theta = 0.0  # 当前眼球上下角(度)，+=下（按 eye_gaze 标定）

    @staticmethod
    def _clamp(v, lim):
        return max(-lim, min(lim, v))

    def update(self, offset, dt=0.1):
        """offset=(左右ox, 上下oy)，归一化 -0.5~0.5；None=没检测到脸。
        dt=距上一帧秒数，步进按时间算(× dt)，使追踪速度与帧率无关。
        gain 单位=度/秒每单位 offset。返回 (theta 上下, psi 左右) 度。"""
        if offset is None:
            # 没脸：眼球慢慢收回正中（按时间衰减，帧率无关）
            k = self.recenter_decay ** (dt / 0.1)
            self.psi *= k
            self.theta *= k
            return self.theta, self.psi

        ox, oy = offset
        tgt_psi, tgt_theta = self.psi, self.theta
        # 死区外才追；步进 × dt，使累积速度与帧率无关（高帧率不再暴冲）
        if abs(ox) > self.deadzone:
            tgt_psi = self.psi + self.gain * ox * self.sign_lr * dt
        if abs(oy) > self.deadzone:
            tgt_theta = self.theta + self.gain * oy * self.sign_ud * dt
        tgt_psi = self._clamp(tgt_psi, self.max_angle)
        tgt_theta = self._clamp(tgt_theta, self.max_angle)
        self.psi += (tgt_psi - self.psi) * self.smooth
        self.theta += (tgt_theta - self.theta) * self.smooth
        return self.theta, self.psi


if __name__ == "__main__":
    # 演示：模拟"脸一直在画面左上(offset=-0.26,-0.11)"时，眼球目标角度怎么逐帧变化。
    # 注意：这是简化演示(offset 固定)。真实闭环里眼球一转、脸就移向中心、offset 会变小，
    #       所以真机上它会收敛停住，而不是一直转到底。真验证要在 Windows 实时跑。
    t = FaceTracker(gain=8.0)
    print("脸固定在画面左上(左0.26, 上0.11)，看眼球目标角度逐帧累积：")
    for k in range(6):
        theta, psi = t.update((-0.26, -0.11))
        print(f"  第{k+1}帧 → 眼球 左右{psi:+.2f}°  上下{theta:+.2f}°")
    print("脸消失后，眼球慢慢回正中：")
    for k in range(4):
        theta, psi = t.update(None)
        print(f"  → 眼球 左右{psi:+.2f}°  上下{theta:+.2f}°")
