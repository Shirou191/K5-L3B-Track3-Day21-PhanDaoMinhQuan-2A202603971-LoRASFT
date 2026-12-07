# Mask audit · A-0002 · decision 3/4

Người dùng: Lo lx-0260 bi tre, doi sang xe khac phu hop giup toi.

## Phần được tính loss (37 / 1194 token)

```text
<tool_call>
{"name": "assign_vehicle", "arguments": {"shipment_id": "LX-0260", "vehicle_id": "XL-89"}}
</tool_call><|im_end|>
```

## Phần bị loại khỏi loss (trích)

```text
"customer_id": "C-002", "origin_hub": "CT1", "dest_city": "Cần Thơ", "status": "in_transit", "cold_chain": 0, "weight_kg": 1800, "promised_date": "2027-03-13", "vehicle_id": "XL-90"}
</tool_response><|im_end|>
<|im_start|>assistant
<tool_call>
{"name": "find_vehicles", "arguments": {"hub": "CT1", "vehicle_type": "truck", "min_capacity_kg": 1800}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
[{"vehicle_id": "XL-89", "type": "truck", "capacity_kg": 3000}, {"vehicle_id": "XL-87", "type": "truck", "capacity_kg": 5000}]
</tool_response><|im_end|>
<|im_start|>assistant
<think>

</think>


```

| Kiểm tra | Kết quả |
|---|---|
| Tool result có bị tính loss không | False |
| Prompt lúc inference là prefix của text training | True |
| Số token supervised theo mode | {'decision': 37, 'all-assistant': 106, 'everything': 1194} |
| Render cả trajectory: số lượt có prefix đúng | 1/4 |

## Nhận xét của bạn

Chỉ 37/1194 token (3.1%) mang loss: đúng một khối `<tool_call>…</tool_call><|im_end|>` của quyết định thứ 3 (`assign_vehicle` LX-0260 → XL-89); system prompt, luật vận hành, schema tool, câu của user, hai lượt tool call trước đó và mọi `<tool_response>` đều là context (xám).
Tool result không được tính loss vì đó là dữ liệu do thế giới (database SQLite) trả về chứ không phải do model sinh ra; nếu train lên nó, model sẽ học cách tự bịa observation (ví dụ tự "đoán" danh sách xe) thay vì chờ tool chạy thật.
Token `<|im_end|>` nằm trong phần supervised nên model học được lúc nào phải dừng, giúp parser đọc đúng một tool call mỗi lượt.
Nếu dùng mode "everything" thì 1194/1194 token mang loss: phần lớn gradient đi vào việc chép lại system prompt dài và tool result, tín hiệu của quyết định thật bị pha loãng khoảng 30 lần, và model bị dạy sinh ra lời của user/tool.
Dòng "render cả trajectory: 1/4" cho thấy chat template của Qwen3 xoá khối `<think>` ở các lượt assistant cũ, nên render cả trajectory một lần sẽ không khớp prompt lúc inference; vì vậy pipeline tách mỗi quyết định thành một dòng riêng, và với dòng đó prompt inference là prefix của text training (True).
