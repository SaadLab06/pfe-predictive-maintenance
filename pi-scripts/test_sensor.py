import time
import board
import busio
import adafruit_adxl34x

i2c = busio.I2C(board.SCL, board.SDA)
accelerometer = adafruit_adxl34x.ADXL345(i2c)

# Set to max data rate for vibration monitoring
accelerometer.data_rate = adafruit_adxl34x.DataRate.RATE_400_HZ
accelerometer.range = adafruit_adxl34x.Range.RANGE_16_G

print("Reading ADXL345... (Ctrl+C to stop)")
while True:
    x, y, z = accelerometer.acceleration
    print(f"X: {x:.4f}  Y: {y:.4f}  Z: {z:.4f} m/s²")
    time.sleep(0.01)
