act_on_controls(actions): act on several controls in one call, by id from the last read_controls.
- Each action is {id, op, value}: op is click, type or select; value is the text or option.
- Ids are valid only until the screen changes; read_controls again after that.
- If a control is missing or an action fails, fall back to the pixels on the screen.
- Never put passwords or {{secret:NAME}} in value: click the field here, then use the normal type action.
- Example: act_on_controls(actions=[{id: "a3", op: "type", value: "Ada"}, {id: "a7", op: "click"}]).
