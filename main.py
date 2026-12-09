        if not response.choices:
            return "The model returned no response. Please try again."
        answer = response.choices[0].message.content
        return answer.strip() if answer else "The model returned an empty response. Please try again."
    except Exception as e:
        print("error generating chat response:", e)
        return "An error happened while generating the answer. Please try again."
