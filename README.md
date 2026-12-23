# Robot UART Dashboard – ESP32 + J1 base + J2–J4 arm + J5 gripper

Ứng dụng desktop Python/Tkinter điều khiển robot gồm **5 servo RC** với quy ước trục:

| Trục | Chức năng | Góc logic mặc định | ESP32 GPIO |
|---|---|---:|---:|
| **J1** | Đế xoay / heading robot | −90°..+90° | GPIO13 |
| **J2** | Khớp tay thứ nhất | −90°..+90° | GPIO14 |
| **J3** | Khớp tay thứ hai | −90°..+90° | GPIO25 |
| **J4** | Khớp tay thứ ba | −90°..+90° | GPIO26 |
| **J5** | Servo gripper | 0°..180° | GPIO32 |

`BASE` được chấp nhận như **bí danh của J1** để dễ đọc chương trình. BASE không phải một trục khác và không phải bí danh của J3. **J3 là khớp tay thứ hai.** GPIO27 tiếp tục dành cho đầu vào giám sát tiếp điểm E-stop phụ NC.

> **Giả định phần cứng:** firmware dành cho năm servo RC điều khiển vị trí bằng PWM. Không dùng trực tiếp cho servo công nghiệp AC/BLDC hoặc driver servo có giao thức riêng.

## 1. Dashboard

- Dashboard gọn với thanh công cụ, tab Robot/Program và cửa sổ cài đặt có các nhóm cấu hình robot, IK và giao diện.
- Tab Robot hiển thị mô hình URDF 3D nhúng mặc định; có thể chuyển sang cửa sổ PyBullet riêng, xoay/zoom mô hình và mở rộng chế độ xem.
- Mô hình có lớp vỏ tầm với hình học tối đa (xấp xỉ, không đảm bảo mọi điểm đều tới được); ô XYZ và bảng waypoint hiển thị kết quả giải IK cùng nguyên nhân không tới được.
- IK có chế độ 2D top-down: đường liền là vùng IK hợp lệ thật (dùng đúng solver và giới hạn khớp sẽ áp dụng khi di chuyển, nên khớp với hình bán nguyệt đối xứng qua trục J1 = 0); đường đứt là vùng tầm với hình học tối đa. Cả hai cập nhật theo Z.
- TCP mặc định là tâm tay kẹp (lấy từ tâm khối lượng của link cuối trong URDF), không phải trục J4; ô "Điểm công cụ" trong cấu hình IK là offset cộng thêm so với tâm tay kẹp. Nhờ vậy vùng làm việc đối xứng quanh J1 = 0 như thực tế.
- Đường dẫn URDF có thể chọn trong Settings → Appearance và được lưu trong `config.json` để tự nạp ở lần mở sau.
- Jog riêng cho J1, J2, J3, J4 và J5. Heading J1 (BASE) được hiển thị bằng số: 0° là hướng trước, góc dương quay theo chiều kim đồng hồ khi nhìn từ trên xuống.
- Hỗ trợ giao diện tối; cửa sổ chính mặc định 1280×720 và có thể thu nhỏ.
- Gripper J5 có slider mức đóng 0–100%, nút OPEN/CLOSE và hai góc OPEN/CLOSE có thể hiệu chuẩn.
- Trình soạn chu trình, kiểm tra cú pháp, START/STOP/EMERGENCY, lưu/mở file `.rbt`, `.gcode`, `.txt`.
- **Add checkpoint to program** tự thêm pose hiện tại của đủ năm trục thành một lệnh `MOVE`.
- IK mặc định dùng bước path 20 mm và feedrate override 200% (10× tốc độ ramp cũ); 100% tương đương 5×. Giá trị được ghi vào từng lệnh `MOVE` khi chạy hoặc xuất path.
- Điểm bắt đầu path được tiếp cận ở tối đa 80% feedrate, chia bước khớp tối đa 15°; firmware giới hạn chuyển động khớp đầu tiên sau ARM ở 20%.
- Path tự chèn thêm điểm để giới hạn bước thay đổi góc khớp còn tối đa 20° mỗi mẫu, trong giới hạn 4000 mẫu; sau đó các mẫu được chia đều lại theo khoảng cách góc khớp để tốc độ mỗi lệnh `MOVE` đều nhau (giảm giật). Các waypoint vẫn được giữ đúng vị trí.
- Ví dụ path TCP nâng lên/hạ xuống trong lúc di chuyển ngang: `examples/bounce_path.json` (mở bằng **Mở path…** trong tab Robot).
- Lệnh nhanh: `WAIT 1.0`, `STOP`, `GRIP OPEN`, `GRIP CLOSE` và mẫu `MOVE`.
- UART ASCII có request ID để ghép ACK đúng lệnh.
- URDF là tùy chọn. Nếu nạp URDF, thứ tự các khớp quay cần là J1 base, J2, J3, J4 arm; revolute thứ năm (nếu có) được dùng cho J5 gripper.

## 2. Cài đặt Python

Yêu cầu Python 3.10+, Tkinter và PyBullet (có trong `requirements.txt`) cho mô hình URDF 3D.

```bash
python -m venv .venv
```

Windows:

```bat
.venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

Linux/macOS:

```bash
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

Dashboard mặc định mở ở chế độ **Chỉ mô phỏng – không gửi UART**.

### Chọn tọa độ bằng camera

Chạy `python camera.py`. Chương trình tự tìm các cạnh trong của dấu băng keo đen hình chữ L, fit chung hai cặp cạnh đối diện song song, rồi hiệu chỉnh keystone theo viewport 67 × 37 cm. Nhấp chuột phải để đặt A, chuột trái để đặt B; khoảng cách A–B theo mm hiển thị trên màn hình. Khoảng cách dùng hiệu chỉnh tỷ lệ toàn cục từ tham chiếu thước 60 mm (ban đầu đo được 48,1 mm). Nhấn `C` để xóa hai điểm, `R` để dò lại các cạnh hoặc `Q` để thoát. Phép hiệu chỉnh áp dụng cho mặt phẳng viewport; nó không thể xóa mặt bên của vật thể 3D nhô khỏi mặt phẳng đó.

Trong dashboard, chọn tab **Camera** và nhấn **Start camera** để mở feed ngay trong cửa sổ chính. Bấm **Calibrate J1 origin** rồi nhấp trục quay J1 trong feed. **Auto-calibrate J1** tìm pose IK hợp lệ xa J1 nhất theo hướng trước tại Z=100 mm (quét bán kính theo bước 1 mm), đưa tay ra gần chu vi ngoài để seam dễ nhìn hơn, rồi tự chạy J1 qua `-90°, -45°, 0°, 45°, 90°` ở tốc độ 10%. Camera nhận dạng đường seam đen/trắng và chờ seam ổn định qua năm khung hình cho mỗi mẫu. Sau ACK của bộ điều khiển, chương trình còn chờ 3 giây để servo cơ khí ổn định. Có thể bấm **Abort calibration**; lỗi phát hiện hoặc xác thực sẽ giữ hiệu chuẩn cũ. Bản đồ J1 năm điểm và hướng khung camera tại J1=0° chỉ được lưu sau khi toàn bộ mẫu hợp lệ; **Clear J1 calibration** khôi phục ánh xạ dấu/offset cũ. Cần camera hoạt động, ESP32 kết nối, servo đã ARM, E-stop nhả và chế độ dry-run tắt. Dù vậy, Z và góc servo là setpoint chứ không phải phản hồi vị trí vật lý; kiểm tra vùng làm việc và luôn sẵn sàng dùng E-stop vật lý. Nhấp mục tiêu và nhấn Enter hoặc **Move to target**; mục tiêu vẫn được xác thực bởi IK đầy đủ trước khi gửi. Đường đứt hiển thị tầm với hình học tối đa đối xứng; đường liền là vùng IK hợp lệ thật (cùng solver/giới hạn khớp với lúc di chuyển, TCP là tâm tay kẹp) nên cũng đối xứng qua trục J1 = 0. Biên tọa độ dùng kích thước viewport 67 × 37 cm trực tiếp, không áp dụng lần nữa hiệu chỉnh thước đo của công cụ độc lập. Chấm đỏ là TCP ước lượng từ setpoint servo hiện tại; servo RC không cung cấp phản hồi vị trí thực.

J1 origin được lưu cùng góc khung camera trong `config.json` và tự nạp lần sau. Không cần hiệu chuẩn lại ở mỗi lần chạy; chỉ nhấn **Calibrate J1 origin** khi muốn thay thế điểm đã lưu, điểm mới sẽ được lưu ngay sau khi chọn.

Để căn chấm đỏ với đầu công cụ thật, kết nối ESP32, ARM servo, tắt dry-run, rồi nhấn **TCP align**. Chụp 3–5 mẫu ở các tư thế khác nhau: đưa robot tới một tư thế an toàn, chờ đứng yên, rồi nhấp đúng tâm TCP trong camera feed; lặp lại sau khi đổi tư thế ít nhất 8° ở một khớp. **Finish TCP (n/5)** chỉ bật sau 3 mẫu; **Cancel TCP** giữ hiệu chuẩn trước đó. Dashboard lấy trung bình các hiệu chỉnh tool **forward/left**, hiển thị độ phân tán RMS để xác nhận, rồi cập nhật cả dự đoán TCP lẫn chuyển động IK. Từng quan sát (góc khớp, tọa độ dự đoán/đo được và sai số) cùng hiệu chuẩn J1, hướng camera và tool offset được lưu trong `config.json` và tự nạp khi khởi động. Phép hiệu chuẩn camera nhìn từ trên không thể suy ra offset theo chiều cao, nên giữ giá trị **up** hiện tại. Bản đồ XY của camera được hiệu chuẩn trên mặt phẳng viewport, không bù sai lệch phối cảnh do TCP ở cao hơn mặt phẳng đó. Không hiệu chuẩn khi robot đang chạy hoặc khi J1 origin/frame chưa được căn đúng.

Tab **Camera** có nút J5 **OPEN/CLOSE**, nút đang được chọn sẽ được tô sáng. Nút **Grip settings** mở phần giới hạn J5 để chỉnh góc OPEN/CLOSE; góc đóng là lệnh vị trí kẹp, không phải lực kẹp đo được. Bật **Grip mode** để nhấp mục tiêu và tự chạy ba pose đã được kiểm tra IK: nâng TCP lên độ cao an toàn, di chuyển phía trên điểm, rồi hạ xuống điểm đã chọn. Chỉnh ô **Clearance +mm** ngay cạnh Grip mode; mặc định là 10 mm, phạm vi 1–100 mm và được lưu vào `config.json`. Ba lệnh chạy trực tiếp ở tốc độ IK đã chọn, không chia thành các mẫu nội suy quỹ đạo; IK tự tính J4 cho từng pose và giữ tool pitch đúng tại điểm cuối. Grip mode chỉ di chuyển robot, không tự đóng gripper.

### Cấu trúc mã nguồn

- `main.py`: điểm chạy ứng dụng.
- `dashboard.py`: cửa sổ và điều khiển Tkinter.
- `comm.py`: giao tiếp UART và ACK request ID.
- `invkin.py`: động học ngược, URDF và nội suy đường đi.
- `viewer.py`: mô phỏng PyBullet tùy chọn.
- `common.py`: hằng số, parser lệnh và dữ liệu hướng dẫn.
- `robot_dashboard.py`: file tương thích cũ; vẫn có thể chạy bằng `python robot_dashboard.py`.

## 3. Đấu nối ESP32 tham khảo

| Chức năng | GPIO ESP32 | Ghi chú |
|---|---:|---|
| Servo J1 – base | 13 | PWM |
| Servo J2 – arm joint 1 | 14 | PWM |
| Servo J3 – arm joint 2 | 25 | PWM |
| Servo J4 – arm joint 3 | 26 | PWM |
| Servo J5 – gripper | 32 | PWM |
| E-stop monitor | 27 | Tiếp điểm phụ NC đóng xuống GND khi khỏe |
| Ground chung | GND | ESP32 và nguồn servo phải chung GND |

Pinout trên là gợi ý cho ESP32 DevKit phổ biến; kiểm tra đúng biến thể board trước khi đấu nối. GPIO32 có PWM trên ESP32 cổ điển. Board ESP32-S2/S3/C3 có thể có pinout/tài nguyên PWM khác.

**Nguồn servo:** không cấp servo từ chân 3V3 hoặc lấy dòng servo lớn từ USB/board. Dùng nguồn DC riêng với điện áp đúng datasheet và đủ dòng đỉnh/stall cho cả năm servo; nối chung GND nguồn servo và ESP32 để tham chiếu PWM. Đặt cầu chì và dây dẫn phù hợp dòng tải.

### Dừng khẩn cấp

GPIO27 chỉ giám sát một tiếp điểm phụ NC, không phải mạch dừng an toàn. Nút E-stop vật lý phải ngắt nguồn servo độc lập bằng mạch/relay/contactor được định mức đúng dòng. Không để ngắt nguồn phụ thuộc vào Python, USB, UART, ESP32 hoặc firmware. Việc detach PWM có thể làm servo mất lực giữ; đánh giá nguy cơ tải rơi/chuyển động trước khi triển khai.

## 4. Nạp firmware

1. Cài Arduino IDE 2.x và gói board ESP32 phù hợp.
2. Cài thư viện **ESP32Servo** trong Library Manager.
3. Mở `firmware_esp32/esp32_servo_controller/esp32_servo_controller.ino`.
4. Chọn board/COM và kiểm tra GPIO, hướng quay, giới hạn cơ khí trước khi nạp.
5. Firmware dùng USB Serial mặc định: 115200 baud, 8-N-1, newline.
6. ESP32 khởi động ở trạng thái DISARMED; servo chỉ được attach PWM sau lệnh ARM.

Nếu dùng UART TTL riêng thay USB Serial, nối TX↔RX, RX↔TX và GND chung; ESP32 dùng mức logic 3.3 V. Không nối RS-232 ±12 V trực tiếp.

## 5. Hiệu chuẩn servo

J1–J4 dùng góc logic −90°..+90° và chuyển sang góc servo vật lý theo:

```text
physical_angle = CENTER_DEG[axis] + DIRECTION[axis] * logical_angle
```

J5 dùng góc servo trực tiếp 0°..180°. Mảng hiệu chuẩn nằm ở đầu firmware:

- `SERVO_PINS[]`: thứ tự J1, J2, J3, J4, J5.
- `CENTER_DEG[]`, `DIRECTION[]`: tâm và chiều J1–J4.
- `LOGICAL_MIN[]`, `LOGICAL_MAX[]`: giới hạn phần mềm từng servo.
- `SERVO_MIN_US[]`, `SERVO_MAX_US[]`: dải xung PWM từng servo.

Các giới hạn −90°..+90° và 0°..180° chỉ là giá trị khởi đầu, không đảm bảo an toàn cho cơ cấu thực tế. Bắt đầu không tải, kiểm tra từng servo với giới hạn nhỏ; hiệu chuẩn góc giữa, chiều quay, điểm chặn cơ khí và xung PWM. Đặt cả giới hạn dashboard trong `config.json` và firmware cho nhất quán.

### Gripper J5

- `0%`: đặt J5 về OPEN angle.
- `100%`: đặt J5 về CLOSE angle.
- Mức ở giữa nội suy giữa hai góc endpoint.
- Nút toggle chuyển giữa OPEN và CLOSE.
- Mặc định OPEN=90°, CLOSE=45° chỉ là giá trị ví dụ; cần hiệu chuẩn khi không tải.

Thanh 0–100% là **vị trí đóng được yêu cầu**, không phải lực kẹp đo được. Servo RC PWM tiêu chuẩn không cung cấp phản hồi lực/vị trí thực.

## 6. Cú pháp chương trình

```gcode
# J1 = base rotation; BASE is an alias for J1
# J2/J3/J4 = three arm joints; J5 = gripper
MOVE J1=0 J2=0 J3=0 J4=0 J5=90
WAIT 0.3

MOVE J1=35 J2=25 J3=20 J4=-15
GRIP CLOSE
WAIT 0.5

MOVE J1=-40 J2=-20 J3=35 J4=10
GRIP OPEN
WAIT 0.5
MOVE J1=0 J2=0 J3=0 J4=0
STOP
```

| Lệnh | Ý nghĩa |
|---|---|
| `J1 30` hoặc `BASE 30` | Quay đế / heading đến +30° |
| `J2 -20` | Khớp tay thứ nhất đến −20° |
| `J3 45` | Khớp tay thứ hai đến +45° |
| `J4 10` | Khớp tay thứ ba đến +10° |
| `J5 25` | Servo gripper đến góc vật lý 25° |
| `MOVE J1=30 J2=-20 J3=45 J4=10 J5=25` | Ra lệnh nhiều servo đồng thời |
| `MOVE J1=30 J2=-20 SPEED=150` | Chạy chuyển động ở 150% feedrate override (7,5× tốc độ ramp cũ); bỏ qua tham số này để giữ tốc độ cũ |
| `MOVE BASE=30 J2=...` | BASE là bí danh của J1; không viết cả BASE và J1 cùng một MOVE |
| `GRIP OPEN` / `GRIP CLOSE` | Dùng OPEN/CLOSE angle đã cấu hình cho J5 |
| `WAIT 1.0` | Chờ 1 giây ở máy tính rồi chạy dòng sau |
| `STOP` | Kết thúc chu trình tại dòng này |
| `# comment` hoặc `; comment` | Chú thích |

**Lưu ý tương thích:** quy ước cũ `BASE/J3` đã bị loại bỏ. Trong bản này, `BASE` luôn là J1; `J3` luôn là khớp tay thứ hai. Hãy cập nhật các file chu trình cũ nếu trước đây bạn đã dùng J3 làm trục đế xoay.

## 7. Checkpoint và lệnh nhanh

1. Dùng slider J1, J2, J3, J4 và J5 để đưa robot tới tư thế cần lưu.
2. Nhấn **Add checkpoint to program**.
3. Dashboard chèn một comment và lệnh tương tự:

```gcode
# CHECKPOINT – captured from manual controls
MOVE J1=12.0 J2=-8.0 J3=35.0 J4=10.0 J5=22.5
```

Checkpoint lấy **setpoint trên dashboard**. Với servo không có encoder/feedback, đây không phải phép đo góc thực độc lập.

## 8. ASCII UART

Mặc định 115200 baud, 8-N-1, kết thúc dòng bằng newline. Dashboard thêm request ID:

```text
@0042 MOVE J1=30 J2=-20 J3=45 J4=10 J5=25
@0043 J1 30
@0044 BASE -10
@0045 J5 25
@0046 STOP
@0047 ESTOP
@0048 RESET
@0049 ARM
@0050 STATUS
```

Phản hồi STATUS ví dụ:

```text
STATUS @50 ARMED=1 ESTOP=0 J1=30.0 J2=-20.0 J3=45.0 J4=10.0 J5=25.0
```

- `OK @id` cho chuyển động được gửi khi setpoint PWM firmware đi hết ramp tới mục tiêu, không chứng minh servo vật lý đã tới vị trí.
- `SPEED=n` tùy chọn trong `MOVE` đặt feedrate override J1–J4 (100% = 5× ramp cũ); bỏ qua tham số để giữ ramp cũ. J5 vẫn đổi trực tiếp tới góc đặt. Tăng tốc từ từ và kiểm tra cơ khí vì servo thật có thể không theo kịp lệnh.
- `STATUS` trả setpoint J1–J5. Heading hiển thị từ J1.
- `STOP` hủy ramp đang chạy và giữ setpoint hiện tại.
- `ESTOP` khóa lệnh và detach PWM; cần E-stop phần cứng độc lập.
- `RESET` chỉ xóa latch khi tiếp điểm NC đang khỏe; sau RESET cần ARM thủ công.
- ESP32 boot DISARMED.

## 9. Kiểm thử

```bash
python -m py_compile dashboard.py viewer.py common.py invkin.py test_parser.py test_invkin.py
python -m unittest -v
```

Unit tests kiểm tra mapping J1–J5, MOVE và feedrate override, nội suy path thích nghi, gripper OPEN/CLOSE, STATUS parsing và UART request-ID ACK. Các test Python không thay thế biên dịch firmware hoặc thử nghiệm với ESP32/servo thật.

## 10. Giới hạn và an toàn

- Heading, slider và checkpoint là setpoint; chưa có phản hồi vị trí thực.
- Vỏ tầm với 3D là giới hạn hình học xấp xỉ, không đại diện cho mọi điểm IK hợp lệ; các giới hạn khớp có thể làm vùng thực tế nhỏ hơn.
- `WAIT` chạy ở máy tính. Servo RC có thể chưa ổn định cơ học ngay khi ACK hoàn tất ramp PWM.
- Bắt đầu thử không tải, tốc độ thấp và hành trình nhỏ; kiểm tra từng servo trước khi lắp tải.
- Không dùng 100% gripper như “lực tối đa” nếu chưa có cảm biến và giới hạn lực độc lập.
